"""
【P2 启动与入库提速确定性单元测试 tests/test_perf_p2_ingest.py】
覆盖方案 A 的三块改造：
1. A1 文件快筛：mtime_ns + size 命中时零内容读取；未命中才 64KB 流式 MD5；
   清单损坏可自愈；向量库被清空时不会被旧清单误跳过。
2. A2 BM25 持久化：纯 JSON gzip 缓存；指纹/分词器/schema 不符自动重建；
   缓存加载后的检索结果与全量分词完全一致。
3. A3 API Embedding 受控并发：batch 大小、并发上限、乱序返回保序、
   429/5xx 重试与重试耗尽整次失败。

运行方式：
    python -m unittest tests.test_perf_p2_ingest -v
"""

import gzip
import hashlib
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import core.embedder as embedder
import core.file_manifest as file_manifest
import core.storage.chroma_kb as chroma_kb
import core.tabular.duckdb_store as duckdb_store
from core.file_manifest import file_md5, load_manifest, prune_manifest, resolve_file_hash, save_manifest
from core.storage.chroma_kb import ChromaDocumentStore
from core.tabular.duckdb_store import DuckDBTableStore


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _touch_new_mtime(path: Path) -> None:
    """显式推进 mtime_ns，避免 Windows 文件时间精度导致快筛误判为未变化。"""
    stat = path.stat()
    new_ns = stat.st_mtime_ns + 2_000_000_000
    os.utime(path, ns=(stat.st_atime_ns, new_ns))


def _stub_load_document(path: Path) -> list[dict]:
    return [{"section": "正文", "text": path.read_text(encoding="utf-8")}]


def _fake_embed_docs(texts: list[str]) -> list[list[float]]:
    return [
        [float(len(text) % 7), float(sum(ord(ch) for ch in text) % 13), 0.25]
        for text in texts
    ]


class _ChromaFixture:
    """在临时目录中隔离 Chroma 扫描目录与向量库路径。"""

    def __init__(self, tmp: Path) -> None:
        self.tmp = tmp
        self.docs = tmp / "docs"
        self.docs.mkdir(parents=True, exist_ok=True)
        self.uploads = tmp / "uploads"
        self.chroma_dir = tmp / "chroma_db"

    def __enter__(self):
        self._patches = [
            patch.multiple(
                chroma_kb,
                DOCS_DIRS=[self.docs],
                UPLOAD_DIR=self.uploads,
                TABULAR_ENABLED=False,
                INDEX_TABLE_SCHEMA_TO_KB=False,
                INCLUDE_DIRS=[],
                EXCLUDE_PATTERNS=[],
                DOC_TEXT_EXTS={".md", ".txt"},
                SUPPORTED_EXTS={".md", ".txt"},
            ),
            patch.object(chroma_kb, "load_document", _stub_load_document),
            patch.object(chroma_kb, "embed_docs", _fake_embed_docs),
        ]
        for item in self._patches:
            item.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        for item in reversed(self._patches):
            item.stop()
        return False


class TestFileManifest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_file_md5_matches_hashlib_for_large_file(self) -> None:
        target = self.root / "large.bin"
        data = (b"0123456789abcdef" * 8192) + b"tail"  # > 64KB，覆盖多次分块
        target.write_bytes(data)
        self.assertEqual(file_md5(target), hashlib.md5(data).hexdigest())

    def test_manifest_roundtrip_and_corruption_recovery(self) -> None:
        path = self.root / "_manifest.json"
        target = self.root / "a.txt"
        target.write_text("hello", encoding="utf-8")
        manifest = load_manifest(path)
        digest, hit = resolve_file_hash(manifest, "a.txt", target)
        self.assertFalse(hit)
        self.assertEqual(digest, hashlib.md5(b"hello").hexdigest())
        self.assertTrue(save_manifest(path, manifest))

        loaded = load_manifest(path)
        self.assertIn("a.txt", loaded["files"])
        _, hit = resolve_file_hash(loaded, "a.txt", target)
        self.assertTrue(hit)

        path.write_text("{not-json", encoding="utf-8")
        recovered = load_manifest(path)
        self.assertEqual(recovered["files"], {})
        digest2, hit2 = resolve_file_hash(recovered, "a.txt", target)
        self.assertFalse(hit2)
        self.assertEqual(digest2, digest)

    def test_prune_manifest(self) -> None:
        manifest = {
            "schema_version": file_manifest.MANIFEST_SCHEMA_VERSION,
            "files": {
                "keep.txt": {"mtime_ns": 1, "size": 1, "hash": "0" * 32},
                "drop.txt": {"mtime_ns": 2, "size": 2, "hash": "1" * 32},
            },
        }
        prune_manifest(manifest, {"keep.txt"})
        self.assertEqual(list(manifest["files"]), ["keep.txt"])


class TestChromaFileFastScreen(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_obj = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.tmp = Path(self.tmp_obj.name)

    def tearDown(self) -> None:
        self.tmp_obj.cleanup()

    def test_second_sync_skips_md5_and_content_read(self) -> None:
        with _ChromaFixture(self.tmp) as fixture:
            _write_text(fixture.docs / "a.md", "苹果香蕉水果早餐" * 20)
            store = ChromaDocumentStore(chroma_dir=fixture.chroma_dir)
            calls: list[str] = []
            real_md5 = file_manifest.file_md5

            def counting_md5(path: Path, *args, **kwargs):
                calls.append(path.name)
                return real_md5(path, *args, **kwargs)

            manifest_path = fixture.chroma_dir / chroma_kb.SYNC_MANIFEST_FILENAME
            with patch.object(file_manifest, "file_md5", counting_md5):
                first = store.sync()
                self.assertEqual(first["updated_files"], 1)
                self.assertEqual(calls, ["a.md"])
                manifest_bytes = manifest_path.read_bytes()
                manifest_mtime = manifest_path.stat().st_mtime_ns

                calls.clear()
                second = store.sync()
                self.assertEqual(second["updated_files"], 0)
                self.assertEqual(second["skipped_files"], 1)
                self.assertEqual(calls, [])

            # 稳态同步不应重复序列化 / 改写清单文件
            self.assertEqual(manifest_path.read_bytes(), manifest_bytes)
            self.assertEqual(manifest_path.stat().st_mtime_ns, manifest_mtime)
            manifest = load_manifest(manifest_path)
            self.assertIn("a.md", manifest["files"])

    def test_content_change_with_same_size_is_detected(self) -> None:
        with _ChromaFixture(self.tmp) as fixture:
            target = fixture.docs / "a.md"
            _write_text(target, "A" * 200)
            store = ChromaDocumentStore(chroma_dir=fixture.chroma_dir)
            store.sync()

            _write_text(target, "B" * 200)
            _touch_new_mtime(target)

            calls: list[str] = []
            real_md5 = file_manifest.file_md5

            def counting_md5(path: Path, *args, **kwargs):
                calls.append(path.name)
                return real_md5(path, *args, **kwargs)

            with patch.object(file_manifest, "file_md5", counting_md5):
                result = store.sync()

            self.assertEqual(calls, ["a.md"])
            self.assertEqual(result["updated_files"], 1)
            self.assertEqual(result["skipped_files"], 0)
            docs = store._get_collection().get(include=["documents"])["documents"]
            self.assertTrue(any("B" * 20 in doc for doc in docs))

    def test_cleared_collection_is_not_skipped_by_stale_manifest(self) -> None:
        with _ChromaFixture(self.tmp) as fixture:
            _write_text(fixture.docs / "a.md", "苹果香蕉水果早餐" * 20)
            store = ChromaDocumentStore(chroma_dir=fixture.chroma_dir)
            store.sync()

            col = store._get_collection()
            ids = col.get()["ids"]
            col.delete(ids=ids)
            self.assertEqual(col.count(), 0)

            calls: list[str] = []
            real_md5 = file_manifest.file_md5

            def counting_md5(path: Path, *args, **kwargs):
                calls.append(path.name)
                return real_md5(path, *args, **kwargs)

            with patch.object(file_manifest, "file_md5", counting_md5):
                result = store.sync()

            # 清单命中只省 MD5，不能代替“向量库是否真的有数据”的判断
            self.assertEqual(calls, [])
            self.assertEqual(result["updated_files"], 1)
            self.assertGreater(col.count(), 0)

    def test_corrupt_manifest_self_heals_without_duplicate_upsert(self) -> None:
        with _ChromaFixture(self.tmp) as fixture:
            _write_text(fixture.docs / "a.md", "苹果香蕉水果早餐" * 20)
            store = ChromaDocumentStore(chroma_dir=fixture.chroma_dir)
            store.sync()

            manifest_path = fixture.chroma_dir / chroma_kb.SYNC_MANIFEST_FILENAME
            manifest_path.write_text("{broken", encoding="utf-8")

            calls: list[str] = []
            real_md5 = file_manifest.file_md5

            def counting_md5(path: Path, *args, **kwargs):
                calls.append(path.name)
                return real_md5(path, *args, **kwargs)

            with patch.object(file_manifest, "file_md5", counting_md5):
                result = store.sync()

            self.assertEqual(calls, ["a.md"])
            self.assertEqual(result["skipped_files"], 1)
            self.assertEqual(result["updated_files"], 0)
            self.assertIn("a.md", load_manifest(manifest_path)["files"])

    def test_deleted_file_is_removed_from_manifest(self) -> None:
        with _ChromaFixture(self.tmp) as fixture:
            _write_text(fixture.docs / "a.md", "苹果香蕉水果早餐" * 20)
            _write_text(fixture.docs / "b.md", "牛奶面包早餐组合" * 20)
            store = ChromaDocumentStore(chroma_dir=fixture.chroma_dir)
            store.sync()

            (fixture.docs / "b.md").unlink()
            result = store.sync()

            self.assertEqual(result["deleted_files"], 1)
            manifest = load_manifest(fixture.chroma_dir / chroma_kb.SYNC_MANIFEST_FILENAME)
            self.assertEqual(set(manifest["files"]), {"a.md"})


class TestDuckDBFileFastScreen(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_obj = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.tmp = Path(self.tmp_obj.name)
        self.docs = self.tmp / "docs"
        self.docs.mkdir(parents=True, exist_ok=True)
        self.db_path = self.tmp / "tables.duckdb"
        self.manifest_path = self.tmp / duckdb_store.TABULAR_MANIFEST_FILENAME

    def tearDown(self) -> None:
        self.tmp_obj.cleanup()

    def _run_sync(self):
        with patch.multiple(
            duckdb_store,
            DOCS_DIRS=[self.docs],
            UPLOAD_DIR=self.tmp / "uploads",
            INCLUDE_DIRS=[],
            EXCLUDE_PATTERNS=[],
            TABULAR_EXTS={".csv"},
        ):
            store = DuckDBTableStore(db_path=self.db_path)
            return store, store.sync()

    def test_second_sync_skips_md5(self) -> None:
        (self.docs / "data.csv").write_text("名称,数量\n苹果,10\n香蕉,20\n", encoding="utf-8")
        calls: list[str] = []
        real_md5 = file_manifest.file_md5

        def counting_md5(path: Path, *args, **kwargs):
            calls.append(path.name)
            return real_md5(path, *args, **kwargs)

        with patch.object(file_manifest, "file_md5", counting_md5):
            store, first = self._run_sync()
            self.assertEqual(first["updated_files"], 1)
            self.assertEqual(calls, ["data.csv"])
            manifest_bytes = self.manifest_path.read_bytes()
            manifest_mtime = self.manifest_path.stat().st_mtime_ns

            calls.clear()
            _, second = self._run_sync()
            self.assertEqual(second["updated_files"], 0)
            self.assertEqual(second["skipped_files"], 1)
            self.assertEqual(calls, [])

        self.assertEqual(self.manifest_path.read_bytes(), manifest_bytes)
        self.assertEqual(self.manifest_path.stat().st_mtime_ns, manifest_mtime)
        self.assertIn("data.csv", load_manifest(self.manifest_path)["files"])

    def test_same_size_content_change_updates_table(self) -> None:
        target = self.docs / "data.csv"
        target.write_text("名称,数量\n苹果,10\n香蕉,20\n", encoding="utf-8")
        store, _ = self._run_sync()

        target.write_text("名称,数量\n梨子,10\n香蕉,20\n", encoding="utf-8")
        _touch_new_mtime(target)
        _, result = self._run_sync()
        self.assertEqual(result["updated_files"], 1)

        query = store.query('SELECT "名称" FROM "data"')
        values = [row[0] for row in query["rows"]]
        self.assertIn("梨子", values)
        self.assertNotIn("苹果", values)

    def test_deleted_database_is_rebuilt_despite_manifest(self) -> None:
        (self.docs / "data.csv").write_text("名称,数量\n苹果,10\n香蕉,20\n", encoding="utf-8")
        _, first = self._run_sync()
        self.assertEqual(first["total_tables"], 1)

        self.db_path.unlink()
        _, second = self._run_sync()
        self.assertEqual(second["updated_files"], 1)
        self.assertEqual(second["total_tables"], 1)

    def test_corrupt_manifest_self_heals(self) -> None:
        (self.docs / "data.csv").write_text("名称,数量\n苹果,10\n香蕉,20\n", encoding="utf-8")
        self._run_sync()
        self.manifest_path.write_text("{broken", encoding="utf-8")

        _, result = self._run_sync()
        self.assertEqual(result["skipped_files"], 1)
        self.assertIn("data.csv", load_manifest(self.manifest_path)["files"])


class TestBM25Cache(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_obj = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.tmp = Path(self.tmp_obj.name)
        self.chroma_dir = self.tmp / "chroma_db"
        self.store = ChromaDocumentStore(chroma_dir=self.chroma_dir)
        self._seed(
            [
                ("doc1#c0", "苹果 香蕉 水果 早餐", 0),
                ("doc1#c1", "香蕉 牛奶 营养 早餐", 1),
                ("doc2#c0", "汽车 轮胎 发动机 保养", 0),
            ]
        )

    def tearDown(self) -> None:
        self.tmp_obj.cleanup()

    def _seed(self, rows: list[tuple[str, str, int]]) -> None:
        col = self.store._get_collection()
        ids = [row[0] for row in rows]
        docs = [row[1] for row in rows]
        metas = [
            {
                "source": row[0].split("#")[0],
                "title": row[0].split("#")[0],
                "section": "正文",
                "chunk_index": row[2],
                "file_hash": "h" * 32,
                "doc_type": ".md",
            }
            for row in rows
        ]
        col.upsert(ids=ids, documents=docs, embeddings=[[0.1, 0.2, 0.3] for _ in rows], metadatas=metas)

    def test_cache_file_is_json_gzip_and_contains_required_fields(self) -> None:
        self.store._get_bm25_index()
        cache_path = self.chroma_dir / chroma_kb.BM25_CACHE_FILENAME
        self.assertTrue(cache_path.exists())
        with gzip.open(cache_path, "rt", encoding="utf-8") as fh:
            payload = json.load(fh)
        for key in (
            "schema_version",
            "tokenizer_id",
            "corpus_fingerprint",
            "ids",
            "docs",
            "metas",
            "tokenized_corpus",
        ):
            self.assertIn(key, payload)
        self.assertEqual(len(payload["tokenized_corpus"]), 3)

    def test_warm_cache_avoids_tokenization_and_keeps_scores(self) -> None:
        first_index = self.store._get_bm25_index()
        hits_before = self.store._search_keyword("香蕉", top_k=10)
        self.assertTrue(hits_before)

        warm = ChromaDocumentStore(chroma_dir=self.chroma_dir)
        with patch.object(chroma_kb, "_tokenize", side_effect=AssertionError("不应重新分词")):
            warm_index = warm._get_bm25_index()
        hits_after = warm._search_keyword("香蕉", top_k=10)

        self.assertEqual(
            [(h["id"], h["bm25_score"]) for h in hits_before],
            [(h["id"], h["bm25_score"]) for h in hits_after],
        )
        self.assertEqual(first_index["corpus_fingerprint"], warm_index["corpus_fingerprint"])
        self.assertEqual(warm_index["idx_by_id"]["doc1#c1"], 1)
        self.assertEqual(warm_index["by_pos"][("doc1", 0)], "苹果 香蕉 水果 早餐")

    def test_corpus_change_invalidates_fingerprint(self) -> None:
        self.store._get_bm25_index()
        self._seed(
            [
                ("doc1#c0", "苹果 香蕉 水果 早餐", 0),
                ("doc1#c1", "香蕉 牛奶 营养 早餐", 1),
                ("doc2#c0", "汽车 轮胎 发动机 保养", 0),
                ("doc3#c0", "火车 高铁 出行 交通", 0),
            ]
        )

        warm = ChromaDocumentStore(chroma_dir=self.chroma_dir)
        calls: list[str] = []
        real_tokenize = chroma_kb._tokenize

        def counting_tokenize(text: str):
            calls.append(text)
            return real_tokenize(text)

        with patch.object(chroma_kb, "_tokenize", counting_tokenize):
            index = warm._get_bm25_index()

        self.assertEqual(len(index["tokenized_corpus"]), 4)
        self.assertEqual(len(calls), 4)

    def test_tampered_cache_payload_rebuilds(self) -> None:
        self.store._get_bm25_index()
        cache_path = self.chroma_dir / chroma_kb.BM25_CACHE_FILENAME
        with gzip.open(cache_path, "rt", encoding="utf-8") as fh:
            payload = json.load(fh)
        payload["docs"][0] = "被篡改的正文"
        with gzip.open(cache_path, "wt", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False)

        calls: list[str] = []
        real_tokenize = chroma_kb._tokenize

        def counting_tokenize(text: str):
            calls.append(text)
            return real_tokenize(text)

        with patch.object(chroma_kb, "_tokenize", counting_tokenize):
            warm = ChromaDocumentStore(chroma_dir=self.chroma_dir)
            warm._get_bm25_index()
        self.assertEqual(len(calls), 3)

    def test_corrupt_or_version_mismatched_cache_rebuilds(self) -> None:
        self.store._get_bm25_index()
        cache_path = self.chroma_dir / chroma_kb.BM25_CACHE_FILENAME
        cache_path.write_bytes(b"not a gzip file")

        calls: list[str] = []
        real_tokenize = chroma_kb._tokenize

        def counting_tokenize(text: str):
            calls.append(text)
            return real_tokenize(text)

        with patch.object(chroma_kb, "_tokenize", counting_tokenize):
            warm = ChromaDocumentStore(chroma_dir=self.chroma_dir)
            warm._get_bm25_index()
        self.assertEqual(len(calls), 3)

        with gzip.open(cache_path, "rt", encoding="utf-8") as fh:
            payload = json.load(fh)
        payload["schema_version"] = 999
        with gzip.open(cache_path, "wt", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False)

        calls.clear()
        with patch.object(chroma_kb, "_tokenize", counting_tokenize):
            warm2 = ChromaDocumentStore(chroma_dir=self.chroma_dir)
            warm2._get_bm25_index()
        self.assertEqual(len(calls), 3)


class _FakeResponse:
    def __init__(self, status_code: int = 200, payload: dict | None = None, headers: dict | None = None):
        self.status_code = status_code
        self._payload = payload or {}
        self.headers = headers or {}

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self) -> dict:
        return self._payload


class _FakeEmbedClient:
    def __init__(self, handler, delay: float = 0.03) -> None:
        self.handler = handler
        self.delay = delay
        self.calls: list[list[str]] = []
        self._lock = threading.Lock()
        self.active = 0
        self.max_active = 0

    def post(self, url: str, headers: dict | None = None, json: dict | None = None):
        batch = list((json or {}).get("input", []))
        with self._lock:
            self.calls.append(batch)
            call_no = len(self.calls)
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            time.sleep(self.delay)
            return self.handler(batch, call_no)
        finally:
            with self._lock:
                self.active -= 1


def _ok_handler(batch: list[str], call_no: int) -> _FakeResponse:
    return _FakeResponse(
        200,
        {
            "data": [
                {"index": idx, "embedding": [float(text[1:]), float(call_no)]}
                for idx, text in enumerate(batch)
            ]
        },
    )


class TestEmbeddingConcurrency(unittest.TestCase):
    def _patch_embedder(self, client: _FakeEmbedClient, **overrides):
        values = {
            "EMBED_PROVIDER": "api",
            "EMBED_API_BASE": "https://api.example.com/v1",
            "EMBED_API_KEY": "sk-test",
            "EMBED_MODEL": "test-embed-model",
            "EMBED_BATCH_SIZE": 2,
            "EMBED_MAX_CONCURRENCY": 3,
            "EMBED_MAX_RETRIES": 2,
        }
        values.update(overrides)
        patches = [patch.object(embedder, key, value) for key, value in values.items()]
        patches.append(patch.object(embedder, "get_http_client", return_value=client))
        return patches

    def test_batches_and_preserves_order_under_concurrency(self) -> None:
        client = _FakeEmbedClient(_ok_handler)
        texts = [f"t{i}" for i in range(10)]
        patches = self._patch_embedder(client)
        for item in patches:
            item.start()
        try:
            vectors = embedder.embed_docs(texts)
        finally:
            for item in reversed(patches):
                item.stop()

        self.assertEqual([vector[0] for vector in vectors], [float(i) for i in range(10)])
        self.assertEqual(len(client.calls), 5)
        self.assertTrue(all(len(batch) <= 2 for batch in client.calls))
        self.assertGreater(client.max_active, 1)
        self.assertLessEqual(client.max_active, 3)

    def test_concurrency_one_falls_back_to_serial(self) -> None:
        client = _FakeEmbedClient(_ok_handler)
        patches = self._patch_embedder(client, EMBED_MAX_CONCURRENCY=1)
        for item in patches:
            item.start()
        try:
            vectors = embedder.embed_docs([f"t{i}" for i in range(6)])
        finally:
            for item in reversed(patches):
                item.stop()

        self.assertEqual([vector[0] for vector in vectors], [float(i) for i in range(6)])
        self.assertEqual(client.max_active, 1)

    def test_transport_error_retries_then_succeeds(self) -> None:
        attempts = {"n": 0}

        def handler(batch: list[str], call_no: int) -> _FakeResponse:
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise httpx.ReadTimeout("temporary timeout")
            return _ok_handler(batch, call_no)

        client = _FakeEmbedClient(handler)
        patches = self._patch_embedder(client)
        for item in patches:
            item.start()
        try:
            with patch.object(embedder, "_retry_delay_seconds", return_value=0.0):
                vectors = embedder.embed_docs(["t0"])
        finally:
            for item in reversed(patches):
                item.stop()

        self.assertEqual(attempts["n"], 2)
        self.assertEqual(vectors[0][0], 0.0)

    def test_non_retryable_status_fails_immediately(self) -> None:
        attempts = {"n": 0}

        def handler(batch: list[str], call_no: int) -> _FakeResponse:
            attempts["n"] += 1
            return _FakeResponse(401, {"error": "unauthorized"})

        client = _FakeEmbedClient(handler)
        patches = self._patch_embedder(client)
        for item in patches:
            item.start()
        try:
            with self.assertRaises(RuntimeError):
                embedder.embed_docs(["t0"])
        finally:
            for item in reversed(patches):
                item.stop()

        self.assertEqual(attempts["n"], 1)

    def test_failure_cancels_queued_batches(self) -> None:
        def handler(batch: list[str], call_no: int) -> _FakeResponse:
            if call_no == 1:
                return _FakeResponse(401, {"error": "unauthorized"})
            time.sleep(0.2)
            return _ok_handler(batch, call_no)

        client = _FakeEmbedClient(handler, delay=0.0)
        patches = self._patch_embedder(
            client,
            EMBED_BATCH_SIZE=1,
            EMBED_MAX_CONCURRENCY=2,
        )
        for item in patches:
            item.start()
        try:
            with self.assertRaises(RuntimeError):
                embedder.embed_docs([f"t{i}" for i in range(10)])
            calls_after_failure = len(client.calls)
            time.sleep(0.3)
            calls_after_wait = len(client.calls)
        finally:
            for item in reversed(patches):
                item.stop()

        # 最多只有 1 个失败请求 + 1 个已在途请求；排队中的 batch 不应继续发送
        self.assertLessEqual(calls_after_failure, 2)
        self.assertEqual(calls_after_wait, calls_after_failure)

    def test_retries_429_then_succeeds(self) -> None:
        attempts = {"n": 0}

        def handler(batch: list[str], call_no: int) -> _FakeResponse:
            attempts["n"] += 1
            if attempts["n"] == 1:
                return _FakeResponse(429, {"error": "rate limited"}, {"Retry-After": "0"})
            return _ok_handler(batch, call_no)

        client = _FakeEmbedClient(handler)
        patches = self._patch_embedder(client)
        for item in patches:
            item.start()
        try:
            vectors = embedder.embed_docs(["t0"])
        finally:
            for item in reversed(patches):
                item.stop()

        self.assertEqual(attempts["n"], 2)
        self.assertEqual(vectors[0][0], 0.0)

    def test_retry_exhaustion_aborts_whole_call(self) -> None:
        attempts = {"n": 0}

        def handler(batch: list[str], call_no: int) -> _FakeResponse:
            attempts["n"] += 1
            return _FakeResponse(503, {"error": "unavailable"}, {"Retry-After": "0"})

        client = _FakeEmbedClient(handler)
        patches = self._patch_embedder(client, EMBED_MAX_RETRIES=1)
        for item in patches:
            item.start()
        try:
            with self.assertRaises(RuntimeError):
                embedder.embed_docs(["t0"])
        finally:
            for item in reversed(patches):
                item.stop()

        self.assertEqual(attempts["n"], 2)

    def test_out_of_order_responses_still_preserve_input_order(self) -> None:
        def handler(batch: list[str], call_no: int) -> _FakeResponse:
            # 第一批故意慢，确保完成顺序与提交顺序相反
            time.sleep(0.08 if call_no == 1 else 0.01)
            return _ok_handler(batch, call_no)

        client = _FakeEmbedClient(handler, delay=0.0)
        texts = [f"t{i}" for i in range(6)]
        patches = self._patch_embedder(client)
        for item in patches:
            item.start()
        try:
            vectors = embedder.embed_docs(texts)
        finally:
            for item in reversed(patches):
                item.stop()

        self.assertEqual([vector[0] for vector in vectors], [float(i) for i in range(6)])

    def test_empty_input_does_not_touch_client(self) -> None:
        client = _FakeEmbedClient(_ok_handler)
        patches = self._patch_embedder(client)
        for item in patches:
            item.start()
        try:
            self.assertEqual(embedder.embed_docs([]), [])
        finally:
            for item in reversed(patches):
                item.stop()
        self.assertEqual(client.calls, [])

    def test_invalid_response_count_raises(self) -> None:
        def handler(batch: list[str], call_no: int) -> _FakeResponse:
            return _FakeResponse(200, {"data": [{"index": 0, "embedding": [0.0]}]})

        client = _FakeEmbedClient(handler)
        patches = self._patch_embedder(client, EMBED_BATCH_SIZE=3)
        for item in patches:
            item.start()
        try:
            with self.assertRaises(RuntimeError):
                embedder.embed_docs(["t0", "t1", "t2"])
        finally:
            for item in reversed(patches):
                item.stop()


if __name__ == "__main__":
    unittest.main(verbosity=2)

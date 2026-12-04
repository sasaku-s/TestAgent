"""
【P2 启动与入库提速实测基准脚本 evals/bench_perf_p2_ingest.py】
全部为本地可复现压测，不依赖真实 API Key：
1. A1 文件快筛：Chroma 文档同步 + DuckDB 表格同步，对比首次同步与二次无变更同步，
   统计 MD5 计算次数、实际哈希字节数与耗时下降比例。
2. A2 BM25 持久化：合成语料冷启动（jieba 分词 + BM25 构建）与热启动（gzip JSON 缓存加载）
   的耗时对比，并校验冷/热检索结果完全一致。
3. A3 API Embedding 受控并发：本地回环 /embeddings 服务固定延迟，
   对比串行 batch 与受控并发 batch 的耗时，统计实际观察到的最大并发数。

用法：
    python evals/bench_perf_p2_ingest.py
    python evals/bench_perf_p2_ingest.py --quick
"""

import argparse
import json
import os
import statistics
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import httpx

EVALS_DIR = Path(__file__).resolve().parent
PROJECT_DIR = EVALS_DIR.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import core.embedder as embedder
import core.file_manifest as file_manifest
import core.storage.chroma_kb as chroma_kb
import core.tabular.duckdb_store as duckdb_store
from core.storage.chroma_kb import ChromaDocumentStore
from core.tabular.duckdb_store import DuckDBTableStore


def _median_ms(values: list[float]) -> float:
    return round(statistics.median(values), 2) if values else 0.0


def _reduction_pct(before: float, after: float) -> float:
    if before <= 0:
        return 0.0
    return round((1.0 - after / before) * 100.0, 2)


def _stub_load_document(path: Path) -> list[dict]:
    return [{"section": "正文", "text": path.read_text(encoding="utf-8")}]


def _fake_embed_docs(texts: list[str]) -> list[list[float]]:
    return [
        [float(len(text) % 7), float(sum(ord(ch) for ch in text) % 13), 0.5]
        for text in texts
    ]


def _counting_md5(stats: dict):
    real_md5 = file_manifest.file_md5

    def wrapper(path: Path, *args, **kwargs):
        stats["md5_calls"] += 1
        stats["bytes_hashed"] += path.stat().st_size
        return real_md5(path, *args, **kwargs)

    return wrapper


def bench_chroma_fast_screen(n_files: int, chars_per_file: int = 4000) -> dict:
    """Chroma 文档同步：首次全量 vs 二次无变更（mtime+size 快筛）。"""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        root = Path(tmp)
        docs = root / "docs"
        docs.mkdir(parents=True, exist_ok=True)
        for idx in range(n_files):
            body = "".join(
                f"第{idx}号设备第{line}条：采购审批、验收付款与安全作业规范说明。\n"
                for line in range(max(1, chars_per_file // 32))
            )
            (docs / f"doc_{idx:03d}.md").write_text(body, encoding="utf-8")

        store = ChromaDocumentStore(chroma_dir=root / "chroma_db")
        patches = [
            patch.multiple(
                chroma_kb,
                DOCS_DIRS=[docs],
                UPLOAD_DIR=root / "uploads",
                TABULAR_ENABLED=False,
                INDEX_TABLE_SCHEMA_TO_KB=False,
                INCLUDE_DIRS=[],
                EXCLUDE_PATTERNS=[],
                DOC_TEXT_EXTS={".md"},
                SUPPORTED_EXTS={".md"},
            ),
            patch.object(chroma_kb, "load_document", _stub_load_document),
            patch.object(chroma_kb, "embed_docs", _fake_embed_docs),
        ]
        for item in patches:
            item.start()
        try:
            stats = {"md5_calls": 0, "bytes_hashed": 0}
            with patch.object(file_manifest, "file_md5", _counting_md5(stats)):
                t0 = time.perf_counter()
                first = store.sync()
                first_ms = (time.perf_counter() - t0) * 1000
                first_stats = dict(stats)

                steady_runs: list[float] = []
                steady_stats = {"md5_calls": 0, "bytes_hashed": 0}
                for _ in range(3):
                    stats.update({"md5_calls": 0, "bytes_hashed": 0})
                    t0 = time.perf_counter()
                    steady = store.sync()
                    steady_runs.append((time.perf_counter() - t0) * 1000)
                    steady_stats["md5_calls"] += stats["md5_calls"]
                    steady_stats["bytes_hashed"] += stats["bytes_hashed"]
        finally:
            for item in reversed(patches):
                item.stop()

        steady_ms = _median_ms(steady_runs)
        return {
            "n_files": n_files,
            "total_bytes": sum(p.stat().st_size for p in docs.iterdir()),
            "first_sync": {
                "ms": round(first_ms, 2),
                **first_stats,
                "updated_files": first["updated_files"],
                "total_chunks": first["total_chunks"],
            },
            "steady_sync": {
                "runs_ms": [round(v, 2) for v in steady_runs],
                "median_ms": steady_ms,
                **steady_stats,
                "updated_files": steady["updated_files"],
                "skipped_files": steady["skipped_files"],
            },
            "reduction_pct": _reduction_pct(first_ms, steady_ms),
        }


def bench_duckdb_fast_screen(n_files: int, rows_per_file: int = 200) -> dict:
    """DuckDB 表格同步：首次解析 vs 二次无变更（mtime+size 快筛）。"""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        root = Path(tmp)
        docs = root / "docs"
        docs.mkdir(parents=True, exist_ok=True)
        for idx in range(n_files):
            lines = ["编号,名称,金额,备注"]
            lines.extend(
                f"{row:04d},物料{idx}-{row},{row * 10},常规采购"
                for row in range(rows_per_file)
            )
            (docs / f"table_{idx:03d}.csv").write_text("\n".join(lines), encoding="utf-8")

        patches = [
            patch.multiple(
                duckdb_store,
                DOCS_DIRS=[docs],
                UPLOAD_DIR=root / "uploads",
                INCLUDE_DIRS=[],
                EXCLUDE_PATTERNS=[],
                TABULAR_EXTS={".csv"},
            )
        ]
        for item in patches:
            item.start()
        try:
            store = DuckDBTableStore(db_path=root / "tables.duckdb")
            stats = {"md5_calls": 0, "bytes_hashed": 0}
            with patch.object(file_manifest, "file_md5", _counting_md5(stats)):
                t0 = time.perf_counter()
                first = store.sync()
                first_ms = (time.perf_counter() - t0) * 1000
                first_stats = dict(stats)

                steady_runs: list[float] = []
                steady_stats = {"md5_calls": 0, "bytes_hashed": 0}
                for _ in range(3):
                    stats.update({"md5_calls": 0, "bytes_hashed": 0})
                    t0 = time.perf_counter()
                    steady = store.sync()
                    steady_runs.append((time.perf_counter() - t0) * 1000)
                    steady_stats["md5_calls"] += stats["md5_calls"]
                    steady_stats["bytes_hashed"] += stats["bytes_hashed"]
        finally:
            for item in reversed(patches):
                item.stop()

        steady_ms = _median_ms(steady_runs)
        return {
            "n_files": n_files,
            "total_bytes": sum(p.stat().st_size for p in docs.iterdir()),
            "first_sync": {
                "ms": round(first_ms, 2),
                **first_stats,
                "updated_files": first["updated_files"],
                "total_tables": first["total_tables"],
            },
            "steady_sync": {
                "runs_ms": [round(v, 2) for v in steady_runs],
                "median_ms": steady_ms,
                **steady_stats,
                "updated_files": steady["updated_files"],
                "skipped_files": steady["skipped_files"],
            },
            "reduction_pct": _reduction_pct(first_ms, steady_ms),
        }


def bench_bm25_cache(n_docs: int) -> dict:
    """BM25 冷启动（全量分词）vs 热启动（gzip JSON 缓存加载）。"""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        root = Path(tmp)
        store = ChromaDocumentStore(chroma_dir=root / "chroma_db")
        col = store._get_collection()

        ids = [f"bench#c{i}" for i in range(n_docs)]
        docs = [
            f"第{i}号设备采购审批流程说明：申请部门提交预算，总工程师复核，"
            f"采购部执行询价与合同签订，验收合格后按比例付款。设备类别编号{i % 17}。"
            for i in range(n_docs)
        ]
        metas = [
            {
                "source": "bench.md",
                "title": "bench",
                "section": "正文",
                "chunk_index": i,
                "file_hash": "h" * 32,
                "doc_type": ".md",
            }
            for i in range(n_docs)
        ]
        embeddings = [[0.1, 0.2, 0.3] for _ in range(n_docs)]
        batch_size = 500
        for start in range(0, n_docs, batch_size):
            end = min(start + batch_size, n_docs)
            col.upsert(
                ids=ids[start:end],
                documents=docs[start:end],
                embeddings=embeddings[start:end],
                metadatas=metas[start:end],
            )

        cold_store = ChromaDocumentStore(chroma_dir=root / "chroma_db")
        t0 = time.perf_counter()
        cold_index = cold_store._get_bm25_index()
        cold_ms = (time.perf_counter() - t0) * 1000

        warm_store = ChromaDocumentStore(chroma_dir=root / "chroma_db")
        t0 = time.perf_counter()
        warm_index = warm_store._get_bm25_index()
        warm_ms = (time.perf_counter() - t0) * 1000

        cold_hits = cold_store._search_keyword("设备 采购 审批", top_k=10)
        warm_hits = warm_store._search_keyword("设备 采购 审批", top_k=10)
        consistent = [
            (h["id"], h["bm25_score"]) for h in cold_hits
        ] == [
            (h["id"], h["bm25_score"]) for h in warm_hits
        ]

        cache_path = root / "chroma_db" / chroma_kb.BM25_CACHE_FILENAME
        token_count = sum(len(tokens) for tokens in cold_index["tokenized_corpus"])
        return {
            "n_docs": n_docs,
            "token_count": token_count,
            "cache_size_kb": round(cache_path.stat().st_size / 1024, 2) if cache_path.exists() else 0.0,
            "cold_build_ms": round(cold_ms, 2),
            "warm_load_ms": round(warm_ms, 2),
            "speedup": round(cold_ms / warm_ms, 2) if warm_ms > 0 else 0.0,
            "retrieval_consistent": consistent,
            "top_ids": [h["id"] for h in warm_hits[:3]],
        }


class _EmbedBenchHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    delay_seconds = 0.08
    _lock = threading.Lock()
    active = 0
    max_active = 0
    request_count = 0

    @classmethod
    def reset_stats(cls) -> None:
        with cls._lock:
            cls.active = 0
            cls.max_active = 0
            cls.request_count = 0

    def log_message(self, format, *args):  # noqa: A002
        return

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        try:
            payload = json.loads(raw.decode("utf-8"))
            inputs = payload.get("input") or []
            cls = type(self)
            with cls._lock:
                cls.active += 1
                cls.max_active = max(cls.max_active, cls.active)
                cls.request_count += 1
            try:
                time.sleep(cls.delay_seconds)
                data = [
                    {"index": idx, "embedding": [float(len(text) % 17), float(idx)]}
                    for idx, text in enumerate(inputs)
                ]
                body = json.dumps({"data": data}).encode("utf-8")
            finally:
                with cls._lock:
                    cls.active -= 1
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            self.wfile.write(body)
        except Exception as exc:  # pragma: no cover - 仅压测服务兜底
            body = json.dumps({"error": str(exc)}).encode("utf-8")
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)


def bench_embedding_concurrency(n_texts: int, batch_size: int = 8, concurrency: int = 4) -> dict:
    """本地回环 /embeddings 固定延迟：串行 vs 受控并发。"""
    saved_no_proxy = os.environ.get("NO_PROXY")
    saved_no_proxy_lower = os.environ.get("no_proxy")
    os.environ["NO_PROXY"] = "127.0.0.1,localhost"
    os.environ["no_proxy"] = "127.0.0.1,localhost"

    server = ThreadingHTTPServer(("127.0.0.1", 0), _EmbedBenchHandler)
    server.daemon_threads = True
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    texts = [f"t{i}" for i in range(n_texts)]
    client = httpx.Client(timeout=30.0)
    base_patches = [
        patch.object(embedder, "EMBED_PROVIDER", "api"),
        patch.object(embedder, "EMBED_API_BASE", f"http://127.0.0.1:{port}/v1"),
        patch.object(embedder, "EMBED_API_KEY", "sk-bench"),
        patch.object(embedder, "EMBED_MODEL", "bench-embed"),
        patch.object(embedder, "EMBED_BATCH_SIZE", batch_size),
        patch.object(embedder, "EMBED_MAX_RETRIES", 0),
        patch.object(embedder, "get_http_client", return_value=client),
    ]

    def _run_once(max_concurrency: int) -> tuple[float, int, int]:
        with patch.object(embedder, "EMBED_MAX_CONCURRENCY", max_concurrency):
            _EmbedBenchHandler.reset_stats()
            t0 = time.perf_counter()
            vectors = embedder.embed_docs(texts)
            elapsed_ms = (time.perf_counter() - t0) * 1000
        if len(vectors) != n_texts:
            raise RuntimeError(f"向量数量异常：{len(vectors)} != {n_texts}")
        return elapsed_ms, _EmbedBenchHandler.max_active, _EmbedBenchHandler.request_count

    for item in base_patches:
        item.start()
    try:
        _run_once(1)  # 预热连接
        serial_runs = [_run_once(1)[0] for _ in range(3)]
        _run_once(concurrency)  # 预热并发线程池
        concurrent_runs = []
        observed_max = 0
        request_count = 0
        for _ in range(3):
            elapsed, max_active, requests = _run_once(concurrency)
            concurrent_runs.append(elapsed)
            observed_max = max(observed_max, max_active)
            request_count = requests
    finally:
        for item in reversed(base_patches):
            item.stop()
        client.close()
        server.shutdown()
        server.server_close()
        if saved_no_proxy is None:
            os.environ.pop("NO_PROXY", None)
        else:
            os.environ["NO_PROXY"] = saved_no_proxy
        if saved_no_proxy_lower is None:
            os.environ.pop("no_proxy", None)
        else:
            os.environ["no_proxy"] = saved_no_proxy_lower

    serial_ms = _median_ms(serial_runs)
    concurrent_ms = _median_ms(concurrent_runs)
    return {
        "n_texts": n_texts,
        "batch_size": batch_size,
        "concurrency": concurrency,
        "batches": (n_texts + batch_size - 1) // batch_size,
        "server_delay_ms": _EmbedBenchHandler.delay_seconds * 1000,
        "serial": {"runs_ms": [round(v, 2) for v in serial_runs], "median_ms": serial_ms},
        "concurrent": {
            "runs_ms": [round(v, 2) for v in concurrent_runs],
            "median_ms": concurrent_ms,
            "observed_max_concurrency": observed_max,
            "request_count": request_count,
        },
        "speedup": round(serial_ms / concurrent_ms, 2) if concurrent_ms > 0 else 0.0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="TestAgent P2 启动与入库提速基准测试")
    parser.add_argument("--quick", action="store_true", help="减小语料规模，便于快速冒烟")
    args = parser.parse_args()

    chroma_files = 20 if args.quick else 80
    duckdb_files = 12 if args.quick else 40
    bm25_docs = 400 if args.quick else 2000
    embed_texts = 32 if args.quick else 64

    print("=" * 72)
    print("TestAgent P2 启动与入库提速实测基准")
    print("=" * 72)

    chroma_report = bench_chroma_fast_screen(chroma_files)
    print(f"\n[A1-a] Chroma 文档快筛（{chroma_report['n_files']} 个文件 / "
          f"{chroma_report['total_bytes'] / 1024:.1f} KB）")
    print(f"  首次同步  : {chroma_report['first_sync']['ms']}ms | MD5={chroma_report['first_sync']['md5_calls']} 次 | "
          f"哈希字节={chroma_report['first_sync']['bytes_hashed']} | 知识块={chroma_report['first_sync']['total_chunks']}")
    print(f"  二次同步  : {chroma_report['steady_sync']['median_ms']}ms | MD5={chroma_report['steady_sync']['md5_calls']} 次 | "
          f"哈希字节={chroma_report['steady_sync']['bytes_hashed']} | 跳过={chroma_report['steady_sync']['skipped_files']}")
    print(f"  耗时下降  : {chroma_report['reduction_pct']}%")

    duckdb_report = bench_duckdb_fast_screen(duckdb_files)
    print(f"\n[A1-b] DuckDB 表格快筛（{duckdb_report['n_files']} 个 CSV / "
          f"{duckdb_report['total_bytes'] / 1024:.1f} KB）")
    print(f"  首次同步  : {duckdb_report['first_sync']['ms']}ms | MD5={duckdb_report['first_sync']['md5_calls']} 次 | "
          f"哈希字节={duckdb_report['first_sync']['bytes_hashed']} | 数据表={duckdb_report['first_sync']['total_tables']}")
    print(f"  二次同步  : {duckdb_report['steady_sync']['median_ms']}ms | MD5={duckdb_report['steady_sync']['md5_calls']} 次 | "
          f"哈希字节={duckdb_report['steady_sync']['bytes_hashed']} | 跳过={duckdb_report['steady_sync']['skipped_files']}")
    print(f"  耗时下降  : {duckdb_report['reduction_pct']}%")

    bm25_report = bench_bm25_cache(bm25_docs)
    print(f"\n[A2] BM25 持久化（{bm25_report['n_docs']} 个文档块 / {bm25_report['token_count']} tokens）")
    print(f"  冷启动全量分词: {bm25_report['cold_build_ms']}ms")
    print(f"  热启动缓存加载: {bm25_report['warm_load_ms']}ms | 加速={bm25_report['speedup']}x | "
          f"缓存={bm25_report['cache_size_kb']}KB")
    print(f"  冷/热检索一致 : {bm25_report['retrieval_consistent']}")

    embed_report = bench_embedding_concurrency(embed_texts)
    print(f"\n[A3] API Embedding 受控并发（{embed_report['n_texts']} 条 / batch={embed_report['batch_size']} / "
          f"并发={embed_report['concurrency']} / 服务延迟={embed_report['server_delay_ms']}ms）")
    print(f"  串行 batch : {embed_report['serial']['median_ms']}ms")
    print(f"  受控并发   : {embed_report['concurrent']['median_ms']}ms | 加速={embed_report['speedup']}x | "
          f"实际最大并发={embed_report['concurrent']['observed_max_concurrency']}")

    report = {
        "chroma_fast_screen": chroma_report,
        "duckdb_fast_screen": duckdb_report,
        "bm25_cache": bm25_report,
        "embedding_concurrency": embed_report,
    }
    out_dir = EVALS_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "bench_perf_p2_ingest_latest.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n基准结果已保存至：{out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

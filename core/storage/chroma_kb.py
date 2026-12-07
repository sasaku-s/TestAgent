"""
【Chroma 文档知识库后端：core/storage/chroma_kb.py】
完整三阶段检索流水线：
1. 离线增量同步：多目录扫描 -> mtime_ns + size 快筛（未命中再流式 MD5） -> 按章节与滑动窗口切块 -> Chroma 入库
2. 双路召回：BM25 关键词检索（Top-20，分词缓存持久化到 gzip JSON） + Chroma 向量检索（Top-20）
3. 融合与精排：RRF 倒数排名融合（取 Top-12） -> Rerank 精排 -> 来源多样性 + 邻域扩展（输出 Top-4）
"""

import fnmatch
import gzip
import hashlib
import json
import logging
import os
import re
import tempfile
import threading
from pathlib import Path

import chromadb
import jieba
from rank_bm25 import BM25Okapi

from config import (
    CHROMA_DIR,
    CHUNK_OVERLAP,
    CHUNK_PROFILE,
    CHUNK_SIZE,
    DOC_TEXT_EXTS,
    DOCS_DIRS,
    EMBED_MODEL,
    ENABLE_RERANK,
    EXCLUDE_PATTERNS,
    HYBRID_RECALL_K,
    INCLUDE_DIRS,
    INDEX_TABLE_SCHEMA_TO_KB,
    KB_MAX_DISTANCE,
    KB_TOP_K,
    MIN_CHUNK_CHARS,
    RERANK_CANDIDATES,
    RRF_K,
    SUPPORTED_EXTS,
    TABULAR_ENABLED,
    UPLOAD_DIR,
)
from core.embedder import embed_docs, embed_query
from core.file_manifest import (
    commit_file_hash,
    inspect_file_hash,
    load_manifest,
    prune_manifest,
    save_manifest,
)
from core.loaders import load_document
from core.reranker import rerank_hits
from core.tabular import get_table_store

logger = logging.getLogger("rag_agent")
jieba.setLogLevel(logging.WARNING)

COLLECTION_NAME = "knowledge_chunks"
SYNC_MANIFEST_FILENAME = "_sync_manifest.json"
BM25_CACHE_FILENAME = "_bm25_cache.json.gz"
BM25_CACHE_SCHEMA_VERSION = 1
BM25_TOKENIZER_ID = "jieba-lcut_for_search-v1"


# 子句级标点（句末标点切分后仍超长时才降级到此层），标点保留在片段尾部
_CLAUSE_PUNCT_RE = re.compile(r"[，、：,][”』」）)\]]*")
# 句末标点：中文句号/问号/叹号/分号（可紧跟右引号、右括号），英文仅匹配后接空白或行尾的句号，
# 避免误切小数点（如 48,388.22）与缩写
_SENTENCE_END_RE = re.compile(r"[。！？；]+[”』」）)\]]*|\.(?=\s+|$)")


def _is_table_line(line: str) -> bool:
    stripped = line.lstrip()
    return stripped.startswith("|") and (
        stripped.endswith("|") or "|" in stripped[1:]
    )


def _split_table_block(table_text: str, size: int) -> list[str]:
    """
    Markdown 表格块切分：
    - 整表不超过 size 时完整保留，绝不拆散；
    - 超长表格严格按行切分，每个续接子块头部自动携带原表的表头行 + 分隔行
      （当表头本身不超过 size * 0.4 时），避免分片变成没有列名的孤立数据行。
    """
    rows = [r for r in table_text.split("\n") if r.strip()]
    if len(table_text) <= size:
        return [table_text]

    # 表头行（+ 分隔行）：第二行只有 | - 空格 时视为 Markdown 分隔行
    has_sep = (
        len(rows) >= 2
        and set(rows[1].replace("|", "").replace(" ", "").replace("-", "")) == set()
    )
    header_prefix = ""
    body_rows = rows
    if len(rows) >= 2:
        body_rows = rows[2:] if has_sep else rows[1:]
        header_prefix = rows[0] + ("\n" + rows[1] if has_sep else "")
        if len(header_prefix) > int(size * 0.4):
            header_prefix = ""

    pieces: list[str] = []
    buf: list[str] = []
    buf_len = len(header_prefix)
    for row in body_rows:
        if buf and buf_len + len(row) + 1 > size:
            pieces.append((header_prefix + "\n" if header_prefix else "") + "\n".join(buf))
            buf, buf_len = [], len(header_prefix)
        buf.append(row)
        buf_len += len(row) + 1
        # 单行数据本身超长（header + row > size）时，独立成块并降级走子句/字符切分，保证块长受控
        if len(header_prefix) + len(row) + 1 > size:
            pieces.append((header_prefix + "\n" if header_prefix else "") + buf.pop())
            buf_len = len(header_prefix)
            tail = pieces.pop()
            body_part = tail[len(header_prefix) + 1 :] if header_prefix else tail
            pieces.extend(_atomic_units(body_part + "\n", size))
    if buf:
        pieces.append((header_prefix + "\n" if header_prefix else "") + "\n".join(buf))
    return pieces


def _sentences(text: str) -> list[str]:
    """按句末标点切成完整句子片段（标点保留在片段尾部）。"""
    parts: list[str] = []
    last = 0
    for m in _SENTENCE_END_RE.finditer(text):
        end = m.end()
        parts.append(text[last:end])
        last = end
    if last < len(text):
        parts.append(text[last:])
    return [p for p in parts if p]


def _sub_clauses(seg: str) -> list[str]:
    """按子句标点切分（标点保留在片段尾部）。"""
    parts: list[str] = []
    last = 0
    for m in _CLAUSE_PUNCT_RE.finditer(seg):
        end = m.end()
        parts.append(seg[last:end])
        last = end
    if last < len(seg):
        parts.append(seg[last:])
    return [p for p in parts if p]


def _split_paragraphs(text: str) -> list[str]:
    """按空行（\\n\\n+，仅中文场景常见的一个及以上空行）切分，换行符保留在段落尾部。"""
    parts = re.split(r"(\n\n+)", text)
    merged: list[str] = []
    i = 0
    while i < len(parts):
        if i + 1 < len(parts) and re.fullmatch(r"\n\n+", parts[i + 1]):
            merged.append(parts[i] + parts[i + 1])
            i += 2
        else:
            merged.append(parts[i])
            i += 1
    return merged


def _atomic_units(text: str, size: int, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """
    把正文按自然边界逐级拆成不超过 size 的原子语义单元：
    段落（\\n\\n）→ 换行（\\n）→ 句末标点（。！？；及英文句号）→ 子句标点（，、：,）→ 字符兜底。
    每层只在上一层的单元仍然超长时才继续下探，且分隔符保留在前一单元尾部。
    字符兜底层滑窗步长为 size - overlap，保留字符级重叠。
    """
    units: list[str] = []

    def _emit(seg: str, level: int) -> None:
        if len(seg) <= size:
            units.append(seg)
            return
        if level == 0:
            for part in _split_paragraphs(seg):
                _emit(part, 1)
        elif level == 1:
            # 按换行切（换行保留在前一行尾部）
            for part in re.split(r"(?<=\n)", seg):
                _emit(part, 2)
        elif level == 2:
            sents = _sentences(seg)
            if len(sents) > 1:
                for part in sents:
                    _emit(part, 3)
            else:
                _emit(seg, 3)
        elif level == 3:
            clauses = _sub_clauses(seg)
            if len(clauses) > 1:
                for part in clauses:
                    _emit(part, 4)
            else:
                _emit(seg, 4)
        else:
            # 字符滑窗硬切兜底：超长且无任何可用标点；步长为 size - overlap，保留字符级重叠
            step = max(1, size - overlap)
            for start in range(0, len(seg), step):
                piece = seg[start : start + size]
                if piece:
                    units.append(piece)
                if start + size >= len(seg):
                    break

    _emit(text, 0)
    return [u for u in units if u.strip()]


def _greedy_pack(units: list[str], size: int, overlap: int) -> list[str]:
    """
    按顺序贪心合并原子单元成块；推入新块时从上一块尾部反向保留总长不超过
    overlap 的完整原子单元（句/行）作为下一块前缀，避免截出半句话。
    """
    pieces: list[str] = []
    buf: list[str] = []
    buf_len = 0
    for unit in units:
        if buf and buf_len + len(unit) > size:
            pieces.append("".join(buf))
            # 自然边界 overlap：从已成块的尾部反向取完整单元（含换行分隔）作前缀
            prefix_units: list[str] = []
            prefix_len = 0
            for u in reversed(buf):
                if prefix_len + len(u.rstrip("\n")) > overlap:
                    break
                prefix_units.insert(0, u)
                prefix_len += len(u)
            prefix = "".join(prefix_units) if prefix_units and any(u.strip() for u in prefix_units) else ""
            if prefix and prefix_len + len(unit) <= size:
                buf = [prefix, unit]
                buf_len = prefix_len + len(unit)
            else:
                buf = [unit]
                buf_len = len(unit)
        else:
            buf.append(unit)
            buf_len += len(unit)
    if buf:
        pieces.append("".join(buf))
    return [p.strip() for p in pieces if len(p.strip()) >= MIN_CHUNK_CHARS]


def _recursive_split(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """
    自然边界优先的递归切块（段落 → 换行 → 句末标点 → 子句标点 → 字符兜底），
    Markdown 表格块先识别为独立单元，整表尽量不拆散，超长表按行切并续接表头。
    """
    if len(text) <= size:
        return [text]

    # 1) 先把连续的 Markdown 表格行整体划为独立单元
    segments: list[tuple[bool, str]] = []  # (is_table, text)
    lines = text.split("\n")
    buf: list[str] = []
    in_table = False
    for line in lines:
        if _is_table_line(line):
            if not in_table and buf:
                segments.append((False, "\n".join(buf)))
                buf = []
            in_table = True
            buf.append(line)
        else:
            if in_table:
                segments.append((True, "\n".join(buf)))
                buf = []
                in_table = False
            buf.append(line)
    if buf:
        segments.append((in_table, "\n".join(buf)))

    # 2) 表格块与普通正文块分别切分，收集全部 <= size 的单元；
    #    相邻单元间补 \n 分隔（尤其正文与表格切换处），避免表头粘连正文尾部
    units: list[str] = []
    prev_kind = None
    for is_table, seg in segments:
        seg = seg.strip("\n")
        if not seg:
            continue
        if units and prev_kind is not None:
            # 前一单元不以换行结尾时补一条分隔换行（长度 1，打包时自然带开）
            units[-1] = units[-1] if units[-1].endswith("\n") else units[-1] + "\n"
        kind = "table" if is_table else "text"
        if is_table:
            pieces = _split_table_block(seg, size)
            # 多个表格子块之间也补换行，防止下一个子块表头粘连上一个子块尾行
            pieces = [p + "\n" for p in pieces[:-1]] + [pieces[-1]] if len(pieces) > 1 else pieces
            units.extend(pieces)
        else:
            units.extend(_atomic_units(seg, size, overlap))
        prev_kind = kind
    # 3) 贪心装箱 + 自然边界 overlap
    return _greedy_pack(units, size, overlap)


def _slide_split(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """向后兼容别名：现内部走自然边界递归切分 `_recursive_split`。"""
    return _recursive_split(text, size, overlap)


def split_sections_to_chunks(title: str, sections: list[dict]) -> list[dict]:
    """把 loaders 解析出的标准章节列表做滑动窗口切块，每块拼上《标题》· 章节上下文。"""
    chunks = []
    for sec in sections:
        sec_title = sec["section"]
        sec_body = sec["text"].strip()
        if len(sec_body) < MIN_CHUNK_CHARS:
            continue
        for sub_text in _slide_split(sec_body):
            chunks.append({
                "section": sec_title,
                "text": f"《{title}》· {sec_title}\n{sub_text}",
            })
    return chunks


def _tokenize(text: str) -> list[str]:
    """BM25 中英文分词器：中文 jieba 搜索引擎切词，英文统一小写并过滤纯标点。"""
    tokens = []
    for tok in jieba.lcut_for_search(text.lower()):
        tok = tok.strip()
        if tok and re.search(r"[\w\u4e00-\u9fff]", tok):
            tokens.append(tok)
    return tokens


def _matches_exclude(rel_path: str, file_path: Path, patterns: list[str]) -> bool:
    for pat in patterns:
        if (
            fnmatch.fnmatch(rel_path, pat)
            or fnmatch.fnmatch(file_path.name, pat)
            or fnmatch.fnmatch(file_path.stem, pat)
        ):
            return True
    return False


def _corpus_fingerprint(ids: list[str], docs: list[str], metas: list[dict]) -> str:
    """对 BM25 语料的 id / 正文 / 元数据做稳定指纹，用于校验磁盘缓存是否仍有效。"""
    digest = hashlib.md5()
    for cid, doc, meta in zip(ids, docs, metas):
        meta_json = json.dumps(meta, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        for part in (cid, doc, meta_json):
            raw = part.encode("utf-8")
            digest.update(len(raw).to_bytes(8, "little"))
            digest.update(raw)
    return digest.hexdigest()


class ChromaDocumentStore:
    """基于 Chroma + 内存 BM25 的默认单机文档知识库实现。"""

    def __init__(self, chroma_dir: Path | None = None) -> None:
        self.chroma_dir = chroma_dir or CHROMA_DIR
        self._client: chromadb.PersistentClient | None = None
        self._bm25_cache: dict | None = None
        # 客户端冷启动双重检查锁：防止多线程并发创建多个 PersistentClient
        self._client_lock = threading.Lock()
        # sync() 互斥：同一时刻只允许一个同步任务，但不阻塞 search()
        self._sync_lock = threading.Lock()
        # BM25 构建防惊群锁 + 不可变快照热切换
        self._bm25_lock = threading.Lock()

    def _get_client(self) -> chromadb.PersistentClient:
        if self._client is None:
            with self._client_lock:
                if self._client is None:
                    self.chroma_dir.mkdir(parents=True, exist_ok=True)
                    self._client = chromadb.PersistentClient(path=str(self.chroma_dir))
        return self._client

    def _get_collection(self):
        client = self._get_client()
        col = client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine", "embed_model": EMBED_MODEL},
        )
        saved_model = col.metadata.get("embed_model")
        if saved_model and saved_model != EMBED_MODEL:
            raise RuntimeError(
                f"向量库使用的模型 ({saved_model}) 与当前配置 ({EMBED_MODEL}) 不一致，请清理 {self.chroma_dir} 后重建。"
            )
        return col

    def count(self) -> int:
        return self._get_collection().count()

    def sync(self) -> dict:
        """
        扫描配置的所有文档目录与上传目录并增量同步（mtime+size 快筛，未命中再算 MD5）。
        原子时序：解析 -> 切块 -> 先算向量 -> upsert -> 差集删尾块 -> 成功后提交 manifest；
        任一环节失败则保留旧数据，绝不先删后算。全程持 _sync_lock（不阻塞 search()）。
        """
        with self._sync_lock:
            col = self._get_collection()
            manifest_path = self.chroma_dir / SYNC_MANIFEST_FILENAME
            manifest = load_manifest(manifest_path)

            existing = col.get(include=["metadatas"])
            old_by_source: dict[str, dict] = {}
            for cid, meta in zip(existing["ids"], existing["metadatas"]):
                src = meta.get("source", "")
                entry = old_by_source.setdefault(
                    src, {"hash": meta.get("file_hash"), "profile": meta.get("chunk_profile"), "ids": []}
                )
                entry["ids"].append(cid)

            current_sources: set[str] = set()
            updated_files = 0
            skipped_files = 0
            failed_files = 0
            kb_mutated = False

            scan_groups: list[tuple[Path, list[Path], str, bool]] = []
            multi_roots = len(DOCS_DIRS) > 1
            for root_dir in DOCS_DIRS:
                if not root_dir.exists():
                    continue
                prefix = f"{root_dir.name}/" if multi_roots else ""
                if INCLUDE_DIRS:
                    candidate_dirs = [root_dir / name for name in INCLUDE_DIRS if (root_dir / name).exists()]
                    scan_dirs = candidate_dirs if candidate_dirs else [root_dir]
                else:
                    scan_dirs = [root_dir]
                scan_groups.append((root_dir, scan_dirs, prefix, True))

            if UPLOAD_DIR.exists():
                scan_groups.append((UPLOAD_DIR, [UPLOAD_DIR], "uploads/", False))

            active_exts = DOC_TEXT_EXTS if TABULAR_ENABLED else SUPPORTED_EXTS
            for root_dir, folders, prefix, apply_exclude in scan_groups:
                for folder in folders:
                    for doc_file in sorted(folder.rglob("*")):
                        if not doc_file.is_file() or doc_file.name.startswith("~$"):
                            continue
                        suffix = doc_file.suffix.lower()
                        if suffix not in active_exts:
                            continue

                        rel_inside = doc_file.relative_to(root_dir).as_posix()
                        rel_path = f"{prefix}{rel_inside}"
                        if apply_exclude and _matches_exclude(rel_inside, doc_file, EXCLUDE_PATTERNS):
                            continue

                        current_sources.add(rel_path)

                        file_hash, _, candidate_entry = inspect_file_hash(manifest, rel_path, doc_file)
                        if (
                            rel_path in old_by_source
                            and old_by_source[rel_path]["hash"] == file_hash
                            and old_by_source[rel_path].get("profile") == CHUNK_PROFILE
                        ):
                            commit_file_hash(manifest, rel_path, candidate_entry)
                            skipped_files += 1
                            continue

                        try:
                            sections = load_document(doc_file)
                            pieces = split_sections_to_chunks(doc_file.stem, sections)
                            if pieces:
                                ids = [f"{rel_path}#c{i}" for i in range(len(pieces))]
                                docs = [p["text"] for p in pieces]
                                metas = [
                                    {
                                        "source": rel_path,
                                        "title": doc_file.stem,
                                        "section": p["section"],
                                        "chunk_index": i,
                                        "file_hash": file_hash,
                                        "doc_type": suffix,
                                        "chunk_profile": CHUNK_PROFILE,
                                    }
                                    for i, p in enumerate(pieces)
                                ]
                                # 最易失败的网络调用最先执行；失败即跳过，旧块原封不动
                                embeddings = embed_docs(docs)
                                col.upsert(ids=ids, documents=docs, embeddings=embeddings, metadatas=metas)
                                stale_ids = [
                                    cid
                                    for cid in old_by_source.get(rel_path, {}).get("ids", [])
                                    if cid not in set(ids)
                                ]
                                if stale_ids:
                                    col.delete(ids=stale_ids)
                                commit_file_hash(manifest, rel_path, candidate_entry)
                                updated_files += 1
                                kb_mutated = True
                            else:
                                # 文档合法解析但无有效切块：先清旧块，再提交指纹
                                old_ids = old_by_source.get(rel_path, {}).get("ids", [])
                                if old_ids:
                                    col.delete(ids=old_ids)
                                    kb_mutated = True
                                commit_file_hash(manifest, rel_path, candidate_entry)
                        except Exception as exc:
                            logger.warning("sync_doc_update_failed file=%s err=%s", rel_path, exc)
                            failed_files += 1
                            continue

            tables_updated = 0
            total_tables = 0
            if TABULAR_ENABLED:
                tab_stats = get_table_store().sync()
                tables_updated = tab_stats["updated_files"]
                total_tables = tab_stats["total_tables"]
                if INDEX_TABLE_SCHEMA_TO_KB:
                    for card in get_table_store().build_schema_cards():
                        src = f"table://{card['table_name']}"
                        current_sources.add(src)
                        if src in old_by_source and old_by_source[src]["hash"] == card["schema_hash"]:
                            continue
                        try:
                            # 先算向量，失败保留旧名片；再 upsert，最后差集清多余旧 ID
                            embeddings = embed_docs([card["text"]])
                            new_ids = [f"{src}#c0"]
                            col.upsert(
                                ids=new_ids,
                                documents=[card["text"]],
                                embeddings=embeddings,
                                metadatas=[{
                                    "source": src,
                                    "title": f"数据表：{card['table_name']}",
                                    "section": "表结构与字段名片",
                                    "chunk_index": 0,
                                    "file_hash": card["schema_hash"],
                                    "doc_type": ".table_schema",
                                }],
                            )
                            stale_ids = [
                                cid
                                for cid in old_by_source.get(src, {}).get("ids", [])
                                if cid not in set(new_ids)
                            ]
                            if stale_ids:
                                col.delete(ids=stale_ids)
                            updated_files += 1
                            kb_mutated = True
                        except Exception as exc:
                            logger.warning(
                                "sync_schema_card_failed table=%s err=%s", card["table_name"], exc
                            )
                            failed_files += 1

            deleted_sources = set(old_by_source.keys()) - current_sources
            for src in deleted_sources:
                col.delete(ids=old_by_source[src]["ids"])
            if deleted_sources:
                kb_mutated = True

            prune_manifest(manifest, current_sources)
            save_manifest(manifest_path, manifest)

            # 尾部热切换（Warm Swap）：知识库发生变更时，由同步线程预先构建好
            # 新一代 BM25 索引并原子替换引用，在线检索零毛刺过渡，无冷启动空窗
            if kb_mutated:
                try:
                    with self._bm25_lock:
                        self._bm25_cache = self._build_bm25_index()
                except Exception as exc:
                    logger.warning("bm25_warm_swap_failed err=%s", exc)
                    self._bm25_cache = None

            return {
                "updated_files": updated_files,
                "skipped_files": skipped_files,
                "deleted_files": len(deleted_sources),
                "failed_files": failed_files,
                "total_chunks": col.count(),
                "tables_updated": tables_updated,
                "total_tables": total_tables,
            }

    def _bm25_cache_path(self) -> Path:
        return self.chroma_dir / BM25_CACHE_FILENAME

    def _load_bm25_tokenized(
        self,
        fingerprint: str,
        ids: list[str],
        docs: list[str],
        metas: list[dict],
    ) -> list[list[str]] | None:
        """读取磁盘 BM25 缓存；schema / 分词器 / 语料指纹 / 内容任一不符都视为失效。"""
        path = self._bm25_cache_path()
        try:
            with gzip.open(path, "rt", encoding="utf-8") as fh:
                raw = json.load(fh)
        except FileNotFoundError:
            return None
        except (OSError, ValueError) as exc:
            logger.warning("bm25_cache_load_failed path=%s err=%s", path, exc)
            return None

        if not isinstance(raw, dict):
            return None
        if raw.get("schema_version") != BM25_CACHE_SCHEMA_VERSION:
            return None
        if raw.get("tokenizer_id") != BM25_TOKENIZER_ID:
            return None
        if raw.get("corpus_fingerprint") != fingerprint:
            return None
        if raw.get("ids") != ids or raw.get("docs") != docs or raw.get("metas") != metas:
            return None

        tokenized = raw.get("tokenized_corpus")
        if not isinstance(tokenized, list) or len(tokenized) != len(ids):
            return None
        if not all(
            isinstance(tokens, list) and all(isinstance(t, str) for t in tokens)
            for tokens in tokenized
        ):
            return None
        return tokenized

    def _save_bm25_cache(
        self,
        fingerprint: str,
        ids: list[str],
        docs: list[str],
        metas: list[dict],
        tokenized: list[list[str]],
    ) -> None:
        """以纯 JSON gzip 原子写回 BM25 分词缓存，禁用 pickle 以避免反序列化风险。"""
        path = self._bm25_cache_path()
        tmp_path: Path | None = None
        payload = {
            "schema_version": BM25_CACHE_SCHEMA_VERSION,
            "tokenizer_id": BM25_TOKENIZER_ID,
            "corpus_fingerprint": fingerprint,
            "ids": ids,
            "docs": docs,
            "metas": metas,
            "tokenized_corpus": tokenized,
        }
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(
                dir=str(path.parent),
                prefix=f"{path.name}.",
                suffix=".tmp",
            )
            os.close(fd)
            tmp_path = Path(tmp_name)
            with gzip.open(tmp_path, "wt", encoding="utf-8", compresslevel=6) as fh:
                json.dump(payload, fh, ensure_ascii=False, separators=(",", ":"))
            os.replace(tmp_path, path)
        except OSError as exc:
            logger.warning("bm25_cache_save_failed path=%s err=%s", path, exc)
            if tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass

    def _build_bm25_index(self) -> dict:
        """构建全新 BM25 索引字典（从 Chroma 全量拉取 + 分词 + 落盘缓存），返回不可变快照。"""
        col = self._get_collection()
        data = col.get(include=["documents", "metadatas"])
        ids = list(data["ids"])
        docs = [doc or "" for doc in data["documents"]]
        metas = [meta or {} for meta in data["metadatas"]]

        fingerprint = _corpus_fingerprint(ids, docs, metas)
        tokenized_corpus = self._load_bm25_tokenized(fingerprint, ids, docs, metas)
        if tokenized_corpus is None:
            tokenized_corpus = [_tokenize(doc) for doc in docs]
            self._save_bm25_cache(fingerprint, ids, docs, metas, tokenized_corpus)

        bm25 = BM25Okapi(tokenized_corpus) if tokenized_corpus else None

        by_pos = {(m["source"], m["chunk_index"]): doc for m, doc in zip(metas, docs)}
        idx_by_id = {cid: m["chunk_index"] for cid, m in zip(ids, metas)}
        return {
            "bm25": bm25,
            "ids": ids,
            "docs": docs,
            "metas": metas,
            "by_pos": by_pos,
            "idx_by_id": idx_by_id,
            "corpus_fingerprint": fingerprint,
            "tokenized_corpus": tokenized_corpus,
        }

    def _get_bm25_index(self) -> dict:
        """取 BM25 索引：优先无锁读局部快照；冷启动加锁双重检查，防并发惊群。"""
        cache = self._bm25_cache
        if cache is not None:
            return cache

        with self._bm25_lock:
            if self._bm25_cache is not None:
                return self._bm25_cache
            new_cache = self._build_bm25_index()
            self._bm25_cache = new_cache
            return new_cache

    def _search_keyword(self, query: str, top_k: int, index: dict | None = None) -> list[dict]:
        index = index if index is not None else self._get_bm25_index()
        if not index["bm25"]:
            return []

        query_tokens = _tokenize(query)
        if not query_tokens:
            return []

        scores = index["bm25"].get_scores(query_tokens)
        scored_indices = sorted(
            (i for i, s in enumerate(scores) if s > 0),
            key=lambda i: scores[i],
            reverse=True,
        )[:top_k]

        return [
            {
                "id": index["ids"][i],
                "title": index["metas"][i]["title"],
                "section": index["metas"][i]["section"],
                "source": index["metas"][i]["source"],
                "content": index["docs"][i],
                "bm25_score": round(float(scores[i]), 3),
            }
            for i in scored_indices
        ]

    def _search_vector(self, query: str, top_k: int, max_distance: float = KB_MAX_DISTANCE) -> list[dict]:
        col = self._get_collection()
        total = col.count()
        if total == 0:
            return []

        res = col.query(
            query_embeddings=[embed_query(query)],
            n_results=min(top_k, total),
        )

        hits = []
        for cid, doc, meta, dist in zip(
            res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
        ):
            if dist <= max_distance:
                hits.append({
                    "id": cid,
                    "title": meta["title"],
                    "section": meta["section"],
                    "source": meta["source"],
                    "content": doc,
                    "distance": round(float(dist), 3),
                })
        return hits

    @staticmethod
    def _diversify_by_source(items: list[dict], top_k: int, max_per_source: int = 2) -> list[dict]:
        selected: list[dict] = []
        overflow: list[dict] = []
        counts: dict[str, int] = {}

        for item in items:
            src = item.get("source", "")
            if counts.get(src, 0) < max_per_source:
                selected.append(item)
                counts[src] = counts.get(src, 0) + 1
                if len(selected) >= top_k:
                    return selected
            else:
                overflow.append(item)

        for item in overflow:
            selected.append(item)
            if len(selected) >= top_k:
                break
        return selected

    def _expand_neighbors(self, hits: list[dict], expand_top: int = 2, window: int = 1, index: dict | None = None) -> list[dict]:
        index = index if index is not None else self._get_bm25_index()
        by_pos = index["by_pos"]
        idx_by_id = index["idx_by_id"]

        claimed: set[tuple[str, int]] = {
            (h["source"], idx_by_id[h["id"]])
            for h in hits
            if h["id"] in idx_by_id
        }

        expanded = []
        for i, item in enumerate(hits):
            copied = dict(item)
            if i < expand_top and item["id"] in idx_by_id:
                src = item["source"]
                center = idx_by_id[item["id"]]
                parts = []
                for pos in range(center - window, center + window + 1):
                    key = (src, pos)
                    if pos != center and key in claimed:
                        continue
                    text = by_pos.get(key)
                    if text:
                        parts.append(text)
                        claimed.add(key)
                if parts:
                    copied["content"] = "\n\n".join(parts)
            expanded.append(copied)
        return expanded

    def search(
        self,
        query: str,
        top_k: int = KB_TOP_K,
        use_rerank: bool = ENABLE_RERANK,
    ) -> list[dict]:
        """执行 BM25 + 向量双路召回 -> RRF 融合 -> Rerank 精排 -> 来源多样性 + 邻域扩展。"""
        # 单次检索全程锁定同一代 BM25 快照，保证关键词召回与邻域扩展的一致性
        bm25_index = self._get_bm25_index()
        kw_hits = self._search_keyword(query, top_k=HYBRID_RECALL_K, index=bm25_index)
        vec_hits = self._search_vector(query, top_k=HYBRID_RECALL_K)

        fused: dict[str, dict] = {}
        for rank, item in enumerate(kw_hits, start=1):
            cid = item["id"]
            entry = fused.setdefault(
                cid,
                {
                    "id": cid,
                    "title": item["title"],
                    "section": item["section"],
                    "source": item["source"],
                    "content": item["content"],
                    "rrf_score": 0.0,
                    "kw_rank": None,
                    "vec_rank": None,
                    "distance": None,
                },
            )
            entry["kw_rank"] = rank
            entry["rrf_score"] += 1.0 / (RRF_K + rank)

        for rank, item in enumerate(vec_hits, start=1):
            cid = item["id"]
            entry = fused.setdefault(
                cid,
                {
                    "id": cid,
                    "title": item["title"],
                    "section": item["section"],
                    "source": item["source"],
                    "content": item["content"],
                    "rrf_score": 0.0,
                    "kw_rank": None,
                    "vec_rank": None,
                    "distance": None,
                },
            )
            entry["vec_rank"] = rank
            entry["distance"] = item["distance"]
            entry["rrf_score"] += 1.0 / (RRF_K + rank)

        candidates = sorted(fused.values(), key=lambda x: x["rrf_score"], reverse=True)
        for c in candidates:
            c["rrf_score"] = round(c["rrf_score"], 4)

        high_confidence = (
            bool(kw_hits)
            and bool(vec_hits)
            and kw_hits[0]["id"] == vec_hits[0]["id"]
        )

        if use_rerank and len(candidates) > 1 and not high_confidence:
            top_candidates = candidates[:RERANK_CANDIDATES]
            ranked = rerank_hits(query, top_candidates, top_k=len(top_candidates))
            final_hits = self._diversify_by_source(ranked, top_k=top_k, max_per_source=2)
            for h in final_hits:
                h["short_circuited"] = False
            logger.info(
                "hybrid_search query=%r kw=%d vec=%d rrf=%d -> rerank top=%d",
                query, len(kw_hits), len(vec_hits), len(top_candidates), len(final_hits),
            )
            return self._expand_neighbors(final_hits, expand_top=2, window=1, index=bm25_index)

        if high_confidence:
            logger.info("hybrid_search query=%r high_confidence shortcut (skip rerank)", query)
        diverse_hits = self._diversify_by_source(candidates, top_k=top_k, max_per_source=2)
        for h in diverse_hits:
            h["short_circuited"] = high_confidence
        return self._expand_neighbors(diverse_hits, expand_top=2, window=1, index=bm25_index)

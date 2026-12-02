"""
【模块 3：Obsidian 混合检索知识库模块 knowledge_base.py】
完整三阶段检索流水线：
1. 离线增量同步：读取 Obsidian .md -> 按 ## 与滑动窗口切块 -> MD5 比对跳过未改文件 -> Chroma 入库
2. 双路召回：BM25 关键词检索（Top-20） + Chroma 向量检索（Top-20），两路共用同一套 chunk_id
3. 融合与精排：RRF 倒数排名融合（取 Top-12） -> CrossEncoder Rerank 精排（输出 Top-4）
"""

import hashlib
import logging
import re
from functools import lru_cache

import chromadb
import jieba
from rank_bm25 import BM25Okapi

from config import (
    CHROMA_DIR,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EMBED_MODEL,
    ENABLE_RERANK,
    EXCLUDE_FILES,
    HYBRID_RECALL_K,
    INCLUDE_DIRS,
    MIN_CHUNK_CHARS,
    NOTES_MAX_DISTANCE,
    NOTES_TOP_K,
    RERANK_CANDIDATES,
    RRF_K,
    SUPPORTED_EXTS,
    UPLOAD_DIR,
    VAULT_DIR,
)
from core.embedder import embed_docs, embed_query
from core.loaders import load_document
from core.reranker import rerank_hits

logger = logging.getLogger("rag_agent")
jieba.setLogLevel(logging.WARNING)  # 关掉 jieba 启动时的刷屏日志

COLLECTION_NAME = "obsidian_notes"

# 内存里的 BM25 索引缓存；每次增量同步发生改动时自动清空，保证和 Chroma 100% 同步
_BM25_CACHE: dict | None = None


# ==================== 【块 1】打开知识库集合（带模型一致性校验） ====================
@lru_cache(maxsize=1)
def _get_chroma_client() -> chromadb.PersistentClient:
    """进程级复用同一个 Chroma 客户端，避免并发冷启动时的初始化竞态。"""
    return chromadb.PersistentClient(path=str(CHROMA_DIR))


def get_notes_collection():
    """获取或创建存放知识库文档块的 Chroma 集合。"""
    client = _get_chroma_client()
    col = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine", "embed_model": EMBED_MODEL},
    )
    saved_model = col.metadata.get("embed_model")
    if saved_model and saved_model != EMBED_MODEL:
        raise RuntimeError(
            f"向量库使用的模型 ({saved_model}) 与当前配置 ({EMBED_MODEL}) 不一致，请删掉 chroma_db 重建。"
        )
    return col


# ==================== 【块 2】文本切块与中英文分词 ====================
def _slide_split(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """对超过字数上限的单个小节做滑动窗口切块，相邻块保留 overlap 字重叠。"""
    if len(text) <= size:
        return [text]
    pieces = []
    step = max(1, size - overlap)
    for start in range(0, len(text), step):
        piece = text[start : start + size].strip()
        if len(piece) >= MIN_CHUNK_CHARS:
            pieces.append(piece)
        if start + size >= len(text):
            break
    return pieces


def split_sections_to_chunks(title: str, sections: list[dict]) -> list[dict]:
    """
    把 loaders 解析出的标准章节列表（[{"section": ..., "text": ...}]）做滑动窗口切块。
    每块正文前都拼上《标题 · 小节名》，让向量和 BM25 都自带主题上下文。
    """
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
    """
    给 BM25 用的中英文分词器：
    - 中文用 jieba 搜索引擎模式切词（不能用 split()，因为中文没有空格）
    - 英文标识符/术语统一转小写，去掉空白和纯标点
    """
    tokens = []
    for tok in jieba.lcut_for_search(text.lower()):
        tok = tok.strip()
        if tok and re.search(r"[\w\u4e00-\u9fff]", tok):
            tokens.append(tok)
    return tokens


# ==================== 【块 3】增量同步知识库文档到 Chroma ====================
def sync_obsidian_notes() -> dict:
    """
    扫描 Obsidian 笔记目录与网页上传目录并增量同步（支持多格式）：
    1. 查库里已有记录的 (source -> file_hash)
    2. 按原始文件字节算 MD5，没改过的文件直接跳过（避免重复解析大 PDF）
    3. 新增/修改过的文件：调用 loaders.load_document 解析 -> 清旧块 -> 切块 upsert
    4. 硬盘已删除的文件：集合差集清理旧块
    """
    global _BM25_CACHE
    col = get_notes_collection()

    existing = col.get(include=["metadatas"])
    old_by_source: dict[str, dict] = {}
    for cid, meta in zip(existing["ids"], existing["metadatas"]):
        src = meta.get("source", "")
        entry = old_by_source.setdefault(src, {"hash": meta.get("file_hash"), "ids": []})
        entry["ids"].append(cid)

    current_sources: set[str] = set()
    updated_files = 0
    skipped_files = 0
    failed_files = 0

    # 扫描组：(根目录, 扫描子目录列表, source 前缀, 是否过滤 EXCLUDE_FILES)
    scan_groups = []
    candidate_dirs = [VAULT_DIR / name for name in INCLUDE_DIRS if (VAULT_DIR / name).exists()]
    vault_scan_dirs = candidate_dirs if candidate_dirs else ([VAULT_DIR] if VAULT_DIR.exists() else [])
    if vault_scan_dirs:
        scan_groups.append((VAULT_DIR, vault_scan_dirs, "", True))
    if UPLOAD_DIR.exists():
        scan_groups.append((UPLOAD_DIR, [UPLOAD_DIR], "uploads/", False))

    for root_dir, folders, prefix, apply_exclude in scan_groups:
        for folder in folders:
            for doc_file in sorted(folder.rglob("*")):
                if not doc_file.is_file() or doc_file.name.startswith("~$"):
                    continue
                suffix = doc_file.suffix.lower()
                if suffix not in SUPPORTED_EXTS:
                    continue
                if apply_exclude and doc_file.stem in EXCLUDE_FILES:
                    continue

                rel_path = f"{prefix}{doc_file.relative_to(root_dir).as_posix()}"
                current_sources.add(rel_path)

                file_hash = hashlib.md5(doc_file.read_bytes()).hexdigest()
                if rel_path in old_by_source and old_by_source[rel_path]["hash"] == file_hash:
                    skipped_files += 1
                    continue

                try:
                    sections = load_document(doc_file)
                except Exception as exc:
                    logger.warning("load_document_failed file=%s err=%s", rel_path, exc)
                    failed_files += 1
                    continue

                # 解析成功后再清旧块，防止解析失败或改短后残留脏数据
                if rel_path in old_by_source:
                    col.delete(ids=old_by_source[rel_path]["ids"])

                pieces = split_sections_to_chunks(doc_file.stem, sections)
                if not pieces:
                    continue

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
                    }
                    for i, p in enumerate(pieces)
                ]
                col.upsert(ids=ids, documents=docs, embeddings=embed_docs(docs), metadatas=metas)
                updated_files += 1

    deleted_sources = set(old_by_source.keys()) - current_sources
    for src in deleted_sources:
        col.delete(ids=old_by_source[src]["ids"])

    # 只要库里发生过增删改，就让 BM25 缓存失效，下次查询自动重建
    if updated_files > 0 or deleted_sources:
        _BM25_CACHE = None

    return {
        "updated_files": updated_files,
        "skipped_files": skipped_files,
        "deleted_files": len(deleted_sources),
        "failed_files": failed_files,
        "total_chunks": col.count(),
    }


# ==================== 【块 4】第 1 路召回：BM25 关键词检索 ====================
def _get_bm25_index() -> dict:
    """从 Chroma 一次性读取所有块，在内存里构建 BM25 索引（和向量库共用同一套 id）。"""
    global _BM25_CACHE
    if _BM25_CACHE is not None:
        return _BM25_CACHE

    col = get_notes_collection()
    data = col.get(include=["documents", "metadatas"])
    ids = data["ids"]
    docs = data["documents"]
    metas = data["metadatas"]

    tokenized_corpus = [_tokenize(doc) for doc in docs]
    bm25 = BM25Okapi(tokenized_corpus) if tokenized_corpus else None

    by_pos = {(m["source"], m["chunk_index"]): doc for m, doc in zip(metas, docs)}
    idx_by_id = {cid: m["chunk_index"] for cid, m in zip(ids, metas)}
    _BM25_CACHE = {
        "bm25": bm25, "ids": ids, "docs": docs, "metas": metas,
        "by_pos": by_pos, "idx_by_id": idx_by_id,
    }
    return _BM25_CACHE


def _search_keyword(query: str, top_k: int) -> list[dict]:
    """BM25 关键词召回：专治英文术语、函数名、精确编号（如 HNSW、InjectedState）。"""
    index = _get_bm25_index()
    if not index["bm25"]:
        return []

    query_tokens = _tokenize(query)
    if not query_tokens:
        return []

    scores = index["bm25"].get_scores(query_tokens)
    # 只保留分数 > 0 的命中项，按 BM25 分数从高到低排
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


# ==================== 【块 5】第 2 路召回：Chroma 向量语义检索 ====================
def _search_vector(query: str, top_k: int, max_distance: float = NOTES_MAX_DISTANCE) -> list[dict]:
    """向量召回：擅长理解同义改写与语义相近表达。"""
    col = get_notes_collection()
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


# ==================== 【块 6】混合检索总入口：BM25 + 向量 -> RRF -> Rerank ====================
def _diversify_by_source(items: list[dict], top_k: int, max_per_source: int = 2) -> list[dict]:
    """
    来源多样性控制：防止最终 Top-K 全部被同一篇长笔记霸榜。
    先按原排序挑选，每篇来源最多占 max_per_source 个名额；不足 top_k 时再从溢出列表补齐。
    """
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


def _expand_neighbors(hits: list[dict], expand_top: int = 2, window: int = 1) -> list[dict]:
    """
    精排后相邻块扩展：只对排最前面的 expand_top 条核心块，
    从内存缓存按 (source, chunk_index ± window) 补齐前后相邻块，防止长代码被腰斩。
    通过 claimed 集合去重，避免相邻命中切片重复拼接正文。
    """
    index = _get_bm25_index()
    by_pos = index["by_pos"]
    idx_by_id = index["idx_by_id"]

    # 先占住每条命中结果自身的核心切片，保证任何结果都不会被前面结果的扩展掏空
    claimed: set[tuple[str, int]] = {
        (h["source"], idx_by_id[h["id"]])
        for h in hits
        if h["id"] in idx_by_id
    }

    expanded = []
    for i, item in enumerate(hits):
        copied = dict(item)
        # 只扩展前 2 条核心结果，避免上下文无脑膨胀 3 倍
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


def search_notes(
    query: str,
    top_k: int = NOTES_TOP_K,
    use_rerank: bool = ENABLE_RERANK,
) -> list[dict]:
    """
    完整三阶段混合检索：
    1. BM25 召回前 20 条 + Chroma 向量召回前 20 条
    2. RRF（倒数排名融合）按 chunk_id 合并去重，不直接加不同尺度的原始分数
    3. CrossEncoder Rerank 对前 12 条候选精排，输出最准的 top_k 条
    """
    kw_hits = _search_keyword(query, top_k=HYBRID_RECALL_K)
    vec_hits = _search_vector(query, top_k=HYBRID_RECALL_K)

    # RRF 融合：用 chunk_id 做键，同一块两边都上榜时累加两次 1 / (RRF_K + rank)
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

    # 先按 RRF 分数从高到低排，取前 RERANK_CANDIDATES（12 条）
    candidates = sorted(fused.values(), key=lambda x: x["rrf_score"], reverse=True)
    for c in candidates:
        c["rrf_score"] = round(c["rrf_score"], 4)

    # 第 3 阶段：交给交叉编码器做 Rerank 精排（召回 12 条 -> 精排留 4 条） 
    # 高置信度短路：BM25第一名和向量第一名重合时，直接跳过rerank。
    high_confidence=(
        bool(kw_hits)
        and bool(vec_hits)
        and kw_hits[0]["id"]==vec_hits[0]["id"]
    )



    if use_rerank and len(candidates) > 1 and not high_confidence:
        top_candidates = candidates[:RERANK_CANDIDATES]
        ranked = rerank_hits(query, top_candidates, top_k=len(top_candidates))
        final_hits = _diversify_by_source(ranked, top_k=top_k, max_per_source=2)
        for h in final_hits:
            h["short_circuited"] = False
        logger.info(
            "hybrid_search query=%r kw=%d vec=%d rrf=%d -> rerank top=%d",
            query, len(kw_hits), len(vec_hits), len(top_candidates), len(final_hits),
        )
        return _expand_neighbors(final_hits, expand_top=2, window=1)
    if high_confidence:
        logger.info("hybrid_search query=%r high_confidence shortcut (skip rerank)", query)
    diverse_hits = _diversify_by_source(candidates, top_k=top_k, max_per_source=2)
    for h in diverse_hits:
        h["short_circuited"] = high_confidence
    return _expand_neighbors(diverse_hits, expand_top=2, window=1)

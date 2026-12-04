"""
【模块 2.5：交叉编码器精排模块 reranker.py】
支持三模式可插拔：
- RERANK_PROVIDER=local：懒加载本地 CrossEncoder
- RERANK_PROVIDER=api：调用标准 /rerank 接口（兼容硅基流动 / Jina / Cohere 等）
- RERANK_PROVIDER=none：跳过精排，直接沿用 RRF 排序
"""

import logging
from functools import lru_cache

from config import (
    LLM_API_KEY,
    MODEL_CACHE_DIR,
    RERANK_API_BASE,
    RERANK_API_KEY,
    RERANK_MODEL,
    RERANK_PROVIDER,
)
from core.http_client import get_http_client

logger = logging.getLogger("rag_agent")


# ==================== 【块 1】本地精排模型懒加载（按需导入 CrossEncoder） ====================
@lru_cache(maxsize=1)
def _get_local_reranker():
    """仅在 local 模式下才导入 CrossEncoder，避免 API/none 模式拖入 PyTorch。"""
    from sentence_transformers import CrossEncoder

    try:
        return CrossEncoder(
            RERANK_MODEL,
            cache_folder=str(MODEL_CACHE_DIR),
            local_files_only=True,
        )
    except Exception:
        logger.info("本地尚未缓存 %s，正在首次下载...", RERANK_MODEL)
        return CrossEncoder(
            RERANK_MODEL,
            cache_folder=str(MODEL_CACHE_DIR),
        )


# ==================== 【块 2】在线 Rerank API 调用 ====================
def _rerank_via_api(query: str, candidates: list[dict], top_k: int) -> list[dict]:
    api_base = RERANK_API_BASE.rstrip("/")
    api_key = RERANK_API_KEY or LLM_API_KEY
    if not api_base:
        raise RuntimeError("RERANK_PROVIDER=api 时必须配置 RERANK_API_BASE。")
    if not api_key:
        raise RuntimeError("RERANK_PROVIDER=api 时必须配置 RERANK_API_KEY（或 LLM_API_KEY）。")

    url = api_base if api_base.endswith("/rerank") else f"{api_base}/rerank"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": RERANK_MODEL,
        "query": query,
        "documents": [item["content"] for item in candidates],
        "top_n": min(top_k, len(candidates)),
    }
    resp = get_http_client().post(url, headers=headers, json=payload)
    resp.raise_for_status()
    results = resp.json().get("results", [])

    scored: list[dict] = []
    for res in results:
        idx = int(res["index"])
        if 0 <= idx < len(candidates):
            copied = dict(candidates[idx])
            copied["rerank_score"] = round(float(res["relevance_score"]), 4)
            scored.append(copied)
    scored.sort(key=lambda x: x["rerank_score"], reverse=True)
    return scored[:top_k]


# ==================== 【块 3】统一精排入口（带异常自动降级） ====================
def rerank_hits(query: str, candidates: list[dict], top_k: int) -> list[dict]:
    """
    对 RRF 融合出的候选块做精排，返回分数最高的 top_k 条。
    RERANK_PROVIDER=none 或推理异常时自动降级为原 RRF 顺序，保证 Agent 不崩溃。
    """
    if not candidates:
        return []
    if RERANK_PROVIDER == "none":
        return candidates[:top_k]

    try:
        if RERANK_PROVIDER == "api":
            return _rerank_via_api(query, candidates, top_k)

        if RERANK_PROVIDER == "local":
            model = _get_local_reranker()
            pairs = [(query, item["content"]) for item in candidates]
            scores = model.predict(pairs, show_progress_bar=False)

            scored = []
            for item, score in zip(candidates, scores):
                copied = dict(item)
                copied["rerank_score"] = round(float(score), 4)
                scored.append(copied)

            scored.sort(key=lambda x: x["rerank_score"], reverse=True)
            return scored[:top_k]

        raise ValueError(f"不支持的 RERANK_PROVIDER：{RERANK_PROVIDER}（可选：local / api / none）")
    except Exception as exc:
        logger.warning("Rerank 执行失败，已自动降级为 RRF 排序：%s", exc)
        return candidates[:top_k]

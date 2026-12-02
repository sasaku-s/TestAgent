"""
【模块 2：向量计算模块 embedder.py】
支持双模式可插拔：
- EMBED_PROVIDER=local：懒加载本地 SentenceTransformer（仅 local 模式才导入 torch/sentence_transformers）
- EMBED_PROVIDER=api：调用标准 OpenAI 兼容 /embeddings 接口，零本地模型依赖
"""

from functools import lru_cache

import httpx

from config import (
    EMBED_API_BASE,
    EMBED_API_KEY,
    EMBED_MODEL,
    EMBED_PROVIDER,
    LLM_API_KEY,
    LLM_BASE_URL,
    MODEL_CACHE_DIR,
    QUERY_INSTRUCTION,
)


# ==================== 【块 1】本地模型懒加载（按需导入 sentence_transformers） ====================
@lru_cache(maxsize=1)
def _get_local_model():
    """仅在 local 模式下才导入 SentenceTransformer，API 模式完全不触发 PyTorch 加载。"""
    from sentence_transformers import SentenceTransformer

    try:
        return SentenceTransformer(
            EMBED_MODEL,
            cache_folder=str(MODEL_CACHE_DIR),
            local_files_only=True,
        )
    except Exception:
        return SentenceTransformer(
            EMBED_MODEL,
            cache_folder=str(MODEL_CACHE_DIR),
        )


# ==================== 【块 2】OpenAI 兼容 /embeddings API 客户端 ====================
def _embed_via_api(texts: list[str]) -> list[list[float]]:
    api_base = (EMBED_API_BASE or LLM_BASE_URL).rstrip("/")
    api_key = EMBED_API_KEY or LLM_API_KEY
    if not api_base:
        raise RuntimeError("EMBED_PROVIDER=api 时必须配置 EMBED_API_BASE（或 LLM_BASE_URL）。")
    if not api_key:
        raise RuntimeError("EMBED_PROVIDER=api 时必须配置 EMBED_API_KEY（或 LLM_API_KEY）。")

    url = api_base if api_base.endswith("/embeddings") else f"{api_base}/embeddings"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    vectors: list[list[float]] = []
    batch_size = 32
    with httpx.Client(timeout=30.0) as client:
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            resp = client.post(
                url,
                headers=headers,
                json={"model": EMBED_MODEL, "input": batch},
            )
            resp.raise_for_status()
            data = sorted(resp.json()["data"], key=lambda item: item["index"])
            vectors.extend(item["embedding"] for item in data)
    return vectors


# ==================== 【块 3】统一对外向量化接口 ====================
def embed_docs(texts: list[str]) -> list[list[float]]:
    """给一批文档块算向量。"""
    if not texts:
        return []
    if EMBED_PROVIDER == "local":
        vecs = _get_local_model().encode(
            texts,
            normalize_embeddings=True,
            batch_size=32,
            show_progress_bar=False,
        )
        return vecs.tolist()
    if EMBED_PROVIDER == "api":
        return _embed_via_api(texts)
    raise ValueError(f"不支持的 EMBED_PROVIDER：{EMBED_PROVIDER}（可选：local / api）")


def embed_query(question: str) -> list[float]:
    """给用户提问算向量；使用 BGE 系列模型时自动拼接官方检索指令。"""
    text = (
        f"{QUERY_INSTRUCTION}{question}"
        if QUERY_INSTRUCTION and "bge" in EMBED_MODEL.lower()
        else question
    )
    if EMBED_PROVIDER == "local":
        vec = _get_local_model().encode(
            text,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vec.tolist()
    if EMBED_PROVIDER == "api":
        return _embed_via_api([text])[0]
    raise ValueError(f"不支持的 EMBED_PROVIDER：{EMBED_PROVIDER}（可选：local / api）")

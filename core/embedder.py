"""
【模块 2：向量计算模块 embedder.py】
整个项目（知识库建索引、知识库查询、长期记忆存取）都只通过这个文件算向量，
从根源上保证“存和查永远用的是同一个 Embedding 模型”。
"""

from functools import lru_cache
from sentence_transformers import SentenceTransformer

from config import EMBED_MODEL, MODEL_CACHE_DIR, QUERY_INSTRUCTION


# ==================== 【块 1】懒加载单例：模型只加载一次 ====================
@lru_cache(maxsize=1)
def get_model() -> SentenceTransformer:
    """
    @lru_cache(maxsize=1) 的作用：
    第一次调用时把本地模型读进内存（约 1~2 秒），之后每次调用直接复用，不会反复加载。
    """
    try:
        # 优先纯离线加载本地缓存，启动快且不依赖外网
        return SentenceTransformer(
            EMBED_MODEL,
            cache_folder=str(MODEL_CACHE_DIR),
            local_files_only=True,
        )
    except Exception:
        # 如果本地还没有缓存，再允许联网下载到缓存目录
        return SentenceTransformer(
            EMBED_MODEL,
            cache_folder=str(MODEL_CACHE_DIR),
        )


# ==================== 【块 2】文档向量化（入库用） ====================
def embed_docs(texts: list[str]) -> list[list[float]]:
    """
    给一批文档块算向量。
    normalize_embeddings=True 把向量长度统一归一化为 1，余弦相似度计算更稳定。
    """
    vecs = get_model().encode(
        texts,
        normalize_embeddings=True,
        batch_size=32,
        show_progress_bar=False,
    )
    return vecs.tolist()


# ==================== 【块 3】问题向量化（查询用） ====================
def embed_query(question: str) -> list[float]:
    """给用户提问算向量：按 bge 官方要求，在问题前拼上检索指令。"""
    vec = get_model().encode(
        QUERY_INSTRUCTION + question,
        normalize_embeddings=True,
        show_progress_bar=False
    )
    return vec.tolist()

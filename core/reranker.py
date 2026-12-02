"""
【模块 2.5：交叉编码器精排模块 reranker.py】
位置：BM25 + 向量双路召回 -> RRF 融合（12 条候选）-> Rerank 精排（选出最准的 4 条）

为什么需要 Rerank（对应开发名词 [[Rerank]]）：
- Embedding（双塔）把“问题”和“文档”分开算向量，速度快，但没法逐字比对细节；
- CrossEncoder（交叉编码器）把“(问题, 文档块)”拼成一整段一起读、直接打相关性分数，
  精度明显更高，但计算慢，所以只对前面召回出来的十几条候选做精排。
"""

import logging
from functools import lru_cache

from sentence_transformers import CrossEncoder

from config import MODEL_CACHE_DIR, RERANK_MODEL

logger = logging.getLogger("rag_agent")


# ==================== 【块 1】懒加载单例：Rerank 模型只加载一次 ====================
@lru_cache(maxsize=1)
def get_reranker() -> CrossEncoder:
    """
    优先从本地缓存目录离线加载；首次运行没有缓存时自动联网下载到 note_qa/models 缓存目录。
    """
    try:
        return CrossEncoder(
            RERANK_MODEL,
            cache_folder=str(MODEL_CACHE_DIR),
            local_files_only=True,
        )
    except Exception:
        logger.info("本地尚未缓存 %s，正在首次下载（约 1.1GB）...", RERANK_MODEL)
        return CrossEncoder(
            RERANK_MODEL,
            cache_folder=str(MODEL_CACHE_DIR),
        )


# ==================== 【块 2】精排函数（带异常自动降级） ====================
def rerank_hits(query: str, candidates: list[dict], top_k: int) -> list[dict]:
    """
    对 RRF 融合出的候选块做交叉编码器打分重排，返回分数最高的 top_k 条。
    如果模型加载或推理失败，自动降级为原 RRF 顺序，保证 Agent 不崩溃。
    """
    if not candidates:
        return []

    try:
        model = get_reranker()
        # 交叉编码器的输入格式：[(问题, 候选文本1), (问题, 候选文本2), ...]
        pairs = [(query, item["content"]) for item in candidates]
        scores = model.predict(pairs,show_progress_bar=False)

        scored = []
        for item, score in zip(candidates, scores):
            copied = dict(item)
            copied["rerank_score"] = round(float(score), 4)
            scored.append(copied)

        # Rerank 分数越大越相关，按降序排列后截断到 top_k
        scored.sort(key=lambda x: x["rerank_score"], reverse=True)
        return scored[:top_k]
    except Exception as exc:
        logger.warning("Rerank 执行失败，已自动降级为 RRF 排序：%s", exc)
        return candidates[:top_k]

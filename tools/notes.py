"""笔记库检索工具：对接 knowledge_base 混合检索与精排。"""

from langchain_core.tools import tool

from config import NOTES_TOP_K
from core.knowledge_base import search_notes


@tool(response_format="content_and_artifact")
def search_obsidian_notes(query: str, top_k: int = NOTES_TOP_K) -> tuple[str, dict]:
    """
    检索用户的 Obsidian 学习笔记库（包含 Python、Agent、RAG、Chroma、LangGraph 等笔记）。
    当用户询问技术概念、代码写法、项目记录或学习笔记里的内容时，必须优先调用此工具。
    如果第一次没找到理想结果，可以换一个更精准的关键词再调用一次。
    """
    hits = search_notes(query=query, top_k=top_k)
    if not hits:
        return (
            "在 Obsidian 笔记库中没有找到相关内容。",
            {"hit_count": 0, "max_rerank_score": None, "max_rrf_score": None, "short_circuited": False},
        )

    # 给每条结果编上 [1] [2] 序号，并标出混合检索与 Rerank 调试信息，方便核对效果
    blocks = []
    for i, h in enumerate(hits, start=1):
        kw_info = f"关键词#{h['kw_rank']}" if h.get("kw_rank") else "关键词未进榜"
        vec_info = f"向量#{h['vec_rank']}" if h.get("vec_rank") else "向量未进榜"
        rerank_info = f"，Rerank={h['rerank_score']}" if "rerank_score" in h else ""
        blocks.append(
            f"[{i}] 出处：{h['title']} · {h['section']}（{kw_info}，{vec_info}{rerank_info}）\n"
            f"{h['content']}"
        )

    rerank_scores = [float(h["rerank_score"]) for h in hits if "rerank_score" in h]
    rrf_scores = [float(h["rrf_score"]) for h in hits if "rrf_score" in h]
    artifact = {
        "hit_count": len(hits),
        "max_rerank_score": max(rerank_scores) if rerank_scores else None,
        "max_rrf_score": max(rrf_scores) if rrf_scores else None,
        "short_circuited": any(bool(h.get("short_circuited")) for h in hits),
    }
    return "\n\n---\n\n".join(blocks), artifact

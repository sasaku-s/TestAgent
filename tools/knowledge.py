"""知识库检索工具：对接 DocumentStore 混合检索与精排，并动态注入当前工作区说明。"""

from langchain_core.tools import tool

from config import KB_TOP_K, WORKSPACE_DESCRIPTION, WORKSPACE_NAME
from core.storage import get_document_store


def build_knowledge_tools() -> list:
    """按当前 workspace 配置构建知识库检索工具。"""
    tool_description = (
        f"检索当前知识库「{WORKSPACE_NAME}」（{WORKSPACE_DESCRIPTION}）。\n"
        "当用户询问知识库内的文档、规范、流程、代码或项目记录时，必须优先调用此工具。\n"
        "如果第一次没找到理想结果，可以换一个更精准的关键词再调用一次。"
    )

    @tool("search_knowledge_base", description=tool_description, response_format="content_and_artifact")
    def search_knowledge_base(query: str, top_k: int = KB_TOP_K) -> tuple[str, dict]:
        hits = get_document_store().search(query=query, top_k=top_k)
        if not hits:
            return (
                f"在知识库「{WORKSPACE_NAME}」中没有找到相关内容。",
                {"hit_count": 0, "max_rerank_score": None, "max_rrf_score": None, "short_circuited": False},
            )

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

    return [search_knowledge_base]

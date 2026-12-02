"""文档导出工具：对接 exporter，将结构化内容导出为 docx/pdf/md。"""

from typing import Annotated

from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState

from core import exporter


@tool
def export_document_tool(
    title: str,
    content: str,
    fmt: str = "docx",
    user_id: Annotated[str, InjectedState("user_id")] = "",
) -> str:
    """
    将整理好的结构化 Markdown 总结导出为文档文件，供用户下载。
    参数：
    - title: 文档标题（简洁明确，不含路径符号）
    - content: 完整的 Markdown 正文（支持标题、列表、表格、代码块）
    - fmt: 导出格式，仅支持 "docx"（默认）、"pdf"、"md"
    仅在用户明确要求导出/生成 Word、PDF 或 Markdown 文件时调用。
    """
    info = exporter.export_document(user_id=user_id, title=title, content=content, fmt=fmt)
    return (
        f"导出成功！文件名：{info['filename']}（格式：{info['format']}，约 {info['chars']} 字）。"
        "请告知用户可在左侧边栏「已导出文档」区域点击下载。"
    )

"""tools 包入口：汇总各领域工具模块，统一提供核心工具集与联网工具集。"""

from .export import export_document_tool
from .memory import build_memory_tools
from .notes import search_obsidian_notes
from .web import WEB_TOOLS


def build_toolsets(base_llm) -> tuple[list, list, list]:
    """返回 (CORE_TOOLS, WEB_TOOLS, TOOLS)，供主编排层按联网开关动态绑定。"""
    core_tools = [
        search_obsidian_notes,
        *build_memory_tools(base_llm),
        export_document_tool,
    ]
    web_tools = list(WEB_TOOLS)
    all_tools = core_tools + web_tools
    return core_tools, web_tools, all_tools

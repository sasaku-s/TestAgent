"""tools 包入口：汇总各领域工具模块，统一提供核心工具集与联网工具集。"""

from .export import export_document_tool
from .knowledge import build_knowledge_tools
from .memory import build_memory_tools
from .sql import build_sql_tools
from .web import WEB_TOOLS


def build_toolsets(base_llm) -> tuple[list, list, list]:
    """返回 (CORE_TOOLS, WEB_TOOLS, TOOLS)，供主编排层按联网开关动态绑定。"""
    core_tools = [
        *build_knowledge_tools(),
        *build_sql_tools(),
        *build_memory_tools(base_llm),
        export_document_tool,
    ]
    web_tools = list(WEB_TOOLS)
    all_tools = core_tools + web_tools
    return core_tools, web_tools, all_tools

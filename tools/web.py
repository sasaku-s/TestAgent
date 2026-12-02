"""受控联网工具：对接 webswitch 限时开关与 webtools 防 SSRF 抓取。"""

from typing import Annotated

from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState

from core import webswitch, webtools


@tool
def web_search_tool(
    query: str,
    user_id: Annotated[str, InjectedState("user_id")],
) -> str:
    """
    在公网搜索资料（仅在用户通过 /web on 开启联网后可用）。
    适用于本地 Obsidian 笔记查不到或需要最新外部资料的场景。
    """
    if not webswitch.is_on(user_id):
        return webswitch.OFF_MESSAGE
    return webtools.web_search(query)


@tool
def fetch_webpage_tool(
    url: str,
    user_id: Annotated[str, InjectedState("user_id")],
) -> str:
    """
    打开公网网页并提取正文文字（仅在联网开启后可用，内置 SSRF 与内网拦截）。
    """
    if not webswitch.is_on(user_id):
        return webswitch.OFF_MESSAGE
    return webtools.fetch_page(url)


WEB_TOOLS = [web_search_tool, fetch_webpage_tool]

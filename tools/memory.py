"""长期记忆工具：对接 memory_store（多租户隔离、语义冲突消解与 HITL 清空审批）。"""

from typing import Annotated

from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState
from langgraph.types import interrupt

from core.memory_store import forget_all, recall, remember_smart


@tool
def recall_user_facts(
    query: str,
    user_id: Annotated[str, InjectedState("user_id")],
) -> str:
    """
    按语义检索当前用户的长期记忆（个人背景、偏好、过往约定等）。
    注意：user_id 由系统自动注入，严格隔离不同用户。
    """
    items = recall(user_id=user_id, query=query)
    if not items:
        return "没有找到与该问题相关的长期记忆。"
    lines = [
        f"- [{m['kind']}] {m['content']}（距离：{m['distance']}）"
        for m in items
    ]
    return "\n".join(lines)


@tool
def clear_my_memories(
    user_id: Annotated[str, InjectedState("user_id")],
) -> str:
    """
    清空当前登录用户的全部长期记忆（高危操作，执行前会强制暂停等待人工确认,无需口头二次确认，直接调用本工具由系统 interrupt() 弹窗审批）。
    """
    # 触发 LangGraph 断点：整张图在这里就地暂停存档，等外部传入 Command(resume=True/False) 再继续
    approved = interrupt({
        "action": "clear_my_memories",
        "user_id": user_id,
        "message": f"高危操作确认：即将清空用户 [{user_id}] 的全部长期记忆，是否确认？(y/n)",
    })
    if not approved:
        return "用户已取消清空操作，长期记忆保持不变。"

    deleted_count = forget_all(user_id=user_id)
    return f"已清空用户 {user_id} 的全部长期记忆（共删除 {deleted_count} 条）。"


def build_memory_tools(base_llm) -> list:
    """组装记忆工具列表；通过工厂参数注入 base_llm，避免反向依赖 agent.py。"""

    @tool
    def remember_user_fact(
        content: str,
        user_id: Annotated[str, InjectedState("user_id")],
        kind: str = "fact",
    ) -> str:
        """
        为当前用户记住一条长期事实或偏好（若与已有记忆重复或冲突会自动去重/更新）。
        注意：user_id 由系统自动注入，模型无需也不应填写。
        """
        return remember_smart(user_id=user_id, content=content, kind=kind, llm=base_llm)

    return [remember_user_fact, recall_user_facts, clear_my_memories]

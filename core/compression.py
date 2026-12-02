"""
【模块 4.5：上下文滚动摘要压缩 compression.py】
从原生版 compression.py 迁移并适配 LangChain BaseMessage / LangGraph MessagesState：
1. 历史消息总字符超过 COMPRESS_TRIGGER_CHARS 后触发压缩
2. 只在「用户消息（HumanMessage / user）」位置切分，绝不把 tool_calls 和 ToolMessage 劈开
3. 保留最近 COMPRESS_KEEP_TURNS 轮原文，更早部分交给裸 LLM 合并旧摘要生成新摘要
4. 严格遵循失败安全顺序：先生成摘要 -> 再归档原文到 archive/YYYY-MM-DD.jsonl -> 都成功才移除旧消息
"""

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage

from config import COMPRESS_KEEP_TURNS, COMPRESS_TRIGGER_CHARS, SUMMARY_HARD_CAP,TOOL_MASK_MIN_CHARS

TOOL_RESULT_PREVIEW = 300  # 拼入对话记录给模型总结时，单条工具结果最多取前 300 字

SUMMARY_PROMPT = (
    "你是对话记录整理员。下面会给你一段「用户」和「助手」的对话记录，"
    "有时还会附上一份「旧摘要」。请写出一份新的摘要，供助手以后接着聊天时参考。\n"
    "要求：\n"
    "- 保留：用户的个人信息、偏好、目标；已达成的决定和约定；双方的称呼和互动方式；"
    "还没做完的事；重要的数字、名字、时间。\n"
    "- 去掉：寒暄、重复的内容、已经完结且不再相关的细节。\n"
    "- 如果给了旧摘要，要把它和新的对话合并成一份完整的摘要，旧摘要里仍然重要的内容不能丢。\n"
    "- 用第三人称（「用户」「助手」），分点列出，总共不超过 800 字。\n"
    "- 只输出摘要正文，不要加标题或解释。"
)


# ==================== 【块 1】消息格式统一适配（兼容 BaseMessage 与 dict） ====================
def _msg_role(msg: Any) -> str:
    if isinstance(msg, HumanMessage):
        return "user"
    if isinstance(msg, AIMessage):
        return "assistant"
    if isinstance(msg, ToolMessage):
        return "tool"
    if isinstance(msg, SystemMessage):
        return "system"
    if isinstance(msg, dict):
        return str(msg.get("role", ""))
    return str(getattr(msg, "type", ""))


def _msg_to_dict(msg: Any) -> dict:
    """把 LangChain BaseMessage 或 dict 转为可 JSON 序列化的标准字典。"""
    if isinstance(msg, dict):
        return dict(msg)

    role = _msg_role(msg)
    content = getattr(msg, "content", "")
    if not isinstance(content, str):
        content = json.dumps(content, ensure_ascii=False)

    data: dict[str, Any] = {
        "id": getattr(msg, "id", None),
        "role": role,
        "content": content,
    }
    tool_calls = getattr(msg, "tool_calls", None)
    if tool_calls:
        data["tool_calls"] = tool_calls
    return data


# ==================== 【块 2】字数统计与安全切分点判断 ====================
def history_chars(messages: list) -> int:
    """估算消息列表总字符数，用于判断是否触发压缩。"""
    return sum(len(json.dumps(_msg_to_dict(m), ensure_ascii=False)) for m in messages)


def split_point(messages: list, keep_turns: int | None = None) -> int:
    """
    返回切分位置索引 cut：messages[:cut] 为待压缩旧部分，messages[cut:] 为保留的最近 keep_turns 轮。
    只在「用户消息」位置切分，保证一组 tool_calls 和它的 ToolMessage 不会被拆散。
    历史不足 keep_turns + 1 轮时返回 0。
    """
    keep = COMPRESS_KEEP_TURNS if keep_turns is None else keep_turns
    if keep <= 0:
        return 0
    user_idx = [i for i, m in enumerate(messages) if _msg_role(m) == "user"]
    if len(user_idx) <= keep:
        return 0
    return user_idx[-keep]


def needs_compression(
    messages: list,
    trigger: int | None = None,
    keep_turns: int | None = None,
) -> bool:
    """同时满足“总字数超阈值”且“存在可安全切分的旧轮次”才触发压缩。"""
    limit = COMPRESS_TRIGGER_CHARS if trigger is None else trigger
    return history_chars(messages) > limit and split_point(messages, keep_turns) > 0


# ==================== 【块 3】对话渲染与 LLM 滚动摘要 ====================
def render_transcript(messages: list) -> str:
    """把待压缩的旧消息整理成人类可读的对话记录，交给模型总结。"""
    lines = []
    for raw in messages:
        m = _msg_to_dict(raw)
        role = m.get("role")
        content = m.get("content") or ""
        if role == "user":
            lines.append(f"用户：{content}")
        elif role == "assistant":
            for tc in m.get("tool_calls") or []:
                name = tc.get("name") or tc.get("function", {}).get("name", "")
                args = tc.get("args") if "args" in tc else tc.get("function", {}).get("arguments", "")
                lines.append(f"（助手调用工具 {name}，参数 {args}）")
            if content:
                lines.append(f"助手：{content}")
        elif role == "tool":
            lines.append(f"（工具返回）{content[:TOOL_RESULT_PREVIEW]}")
    return "\n".join(lines)


def summarize_with_llm(llm, old_messages: list, prev_summary: str = "") -> str:
    """调用裸 LLM（未绑定工具）合并旧摘要与旧对话，生成新摘要。"""
    parts = []
    if prev_summary:
        parts.append(f"【旧摘要】\n{prev_summary}")
    parts.append(f"【对话记录】\n{render_transcript(old_messages)}")

    resp = llm.invoke([
        SystemMessage(content=SUMMARY_PROMPT),
        HumanMessage(content="\n\n".join(parts)),
    ])
    text = getattr(resp, "content", "") or ""
    return str(text).strip()[:SUMMARY_HARD_CAP]


# ==================== 【块 4】原文归档、失败安全压缩与原子文件读写 ====================
def archive_messages(messages: list, archive_dir: Path) -> None:
    """将被压缩掉的原始消息追加归档到 archive/YYYY-MM-DD.jsonl，确保原文永不丢失。"""
    archive_dir.mkdir(parents=True, exist_ok=True)
    path = archive_dir / f"{datetime.now():%Y-%m-%d}.jsonl"
    with path.open("a", encoding="utf-8") as f:
        for m in messages:
            f.write(json.dumps(_msg_to_dict(m), ensure_ascii=False) + "\n")


def compress_messages(
    llm,
    messages: list,
    prev_summary: str,
    archive_dir: Path,
    keep_turns: int | None = None,
) -> tuple[list[str], str, bool]:
    """
    执行一次压缩，返回 (待移除的旧消息 id 列表, 新摘要, 是否真的执行了压缩)。
    顺序严格不可颠倒：先生成摘要 -> 校验非空 -> 再归档原文 -> 最后返回待移除 id。
    任意一步抛异常都会中断，调用方保持原状态不动（失败安全）。
    """
    cut = split_point(messages, keep_turns)
    if cut == 0:
        return [], prev_summary, False

    old_msgs = messages[:cut]
    new_summary = summarize_with_llm(llm, old_msgs, prev_summary)
    if not new_summary:
        raise ValueError("模型返回了空摘要，取消本次压缩以保护上下文。")

    archive_messages(old_msgs, archive_dir)
    remove_ids = [
        str(getattr(m, "id"))
        for m in old_msgs
        if getattr(m, "id", None) is not None
    ]
    return remove_ids, new_summary, True


def load_summary(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def save_summary(path: Path, text: str) -> None:
    """原子写入：先写 .tmp 临时文件再 replace，防止写一半程序崩溃损坏文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


# 块5 旧轮次工具输出折叠
def _extract_tool_sources(text:str) ->list[str]:
    """从 search_obsidian_notes 的输出抽出出处标题，折叠后模型仍知道之前查过哪些笔记"""
    seen:list[str]=[]
    for title in re.findall(r"出处：([^（\n]+)",text):
        title =title.strip()
        if title and title not in seen:
            seen.append(title)
    return seen[:4]

def mask_old_tool_messages(
        messages:list,
        min_chars:int=TOOL_MASK_MIN_CHARS,
) -> tuple[list,int]:
    """
    纯视图层折叠：只压缩[最后一条用户消息之前]的超长的ToolMessage，返回新消息列表
    关键约束：
    1.绝不原地修改原对象，避免污染 LangGraph State和SqliteSaver存档；
    2.当前轮刚查出来的ToolMessage原样保留，保证当前回答引用准确，不影响CRAG读取Rerank分数。
    """
    last_human_idx=-1
    for i in range(len(messages)-1,-1,-1):
        if _msg_role(messages[i])=="user":
            last_human_idx=i
            break
    if last_human_idx<=0:
        return list(messages),0
    masked: list = []
    saved_chars = 0
    for i, msg in enumerate(messages):
        if i < last_human_idx and isinstance(msg, ToolMessage):
            raw = msg.content if isinstance(msg.content, str) else json.dumps(msg.content, ensure_ascii=False)
            if len(raw) >= min_chars:
                tool_name = msg.name or "tool"
                sources = _extract_tool_sources(raw)
                source_hint = f"；命中出处：{' / '.join(sources)}" if sources else ""
                placeholder = f"[历史工具输出已折叠：{tool_name}，原长 {len(raw)} 字{source_hint}]"
                masked.append(
                    ToolMessage(
                        content=placeholder,
                        tool_call_id=msg.tool_call_id,
                        name=msg.name,
                    )
                )
                saved_chars += max(0, len(raw) - len(placeholder))
                continue
        masked.append(msg)

    return masked, saved_chars
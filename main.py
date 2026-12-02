"""
【模块 6：命令行交互入口 main.py】
把知识库增量同步、多轮对话循环、用户切换演示、以及高危操作人工审批串起来。

运行方式：
    python main.py
"""

from langgraph.types import Command

from core import webswitch
from agent import chat_turn_stream
from core.knowledge_base import sync_obsidian_notes


# ==================== 【块 1】启动时自动增量同步 Obsidian 笔记 ====================
def startup_sync() -> None:
    print("正在检查并增量同步 Obsidian 笔记到 Chroma 向量库...")
    stats = sync_obsidian_notes()
    print(
        f"同步完成！新增/更新 {stats['updated_files']} 篇，"
        f"跳过未改动 {stats['skipped_files']} 篇，"
        f"清理已删除 {stats['deleted_files']} 篇，"
        f"当前库内共 {stats['total_chunks']} 个知识块。\n"
    )


# ==================== 【块 2】主交互循环（支持切换用户与人工审批） ====================
def run_cli() -> None:
    startup_sync()

    user_id = "alice"
    thread_id = f"session-{user_id}"

    print("=" * 60)
    print("Obsidian RAG + 长期记忆 Agent（LangGraph + Chroma）已启动")
    print(f"当前登录用户：{user_id}（会话：{thread_id}）")
    print("快捷命令：/user <名字> 切换用户 | /web on [分钟] / /web off 联网开关 | /sync 同步 | /quit 退出")
    print("=" * 60)

    while True:
        try:
            text = input(f"\n[{user_id}] 你: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break

        if not text:
            continue
        if text == "/quit":
            print("再见！")
            break
        if text == "/sync":
            startup_sync()
            continue
        if text == "/web" or text.startswith("/web "):
            arg = text[4:].strip()
            print(webswitch.command(user_id, arg))
            continue
        if text.startswith("/user "):
            new_user = text.split(maxsplit=1)[1].strip()
            if new_user:
                user_id = new_user
                thread_id = f"session-{user_id}"
                print(f"已切换当前用户为：{user_id}（会话：{thread_id}）")
            continue

        # 1）发送用户输入给 LangGraph
        # 用一个循环统一处理“正常流式输出”和“审批中断后继续流式回复”
        current_input:str | Command=text
        while True:
            interrupt_info=None
            printed_prefix=False

            for event in chat_turn_stream(
                user_id=user_id,
                thread_id=thread_id,
                user_input=current_input,
            ):
                etype=event["type"]
                if etype=="tool":
                    print(f"\n[正在调用工具: {event['name']}...]", flush=True)
                elif etype=="token":
                    if not printed_prefix:
                        print("\nAI:",end="",flush=True)
                        printed_prefix=True
                    print(event["content"],end="",flush=True)
                elif etype=="interrupt":
                    interrupt_info=event["info"]

            if printed_prefix:
                print()

            # 如果没有终端，结束while
            if interrupt_info is None:
                break

            # 如果触发，等用户确认，换Command（resume=。。。）
            print(f"\n[系统暂停等待审批]{interrupt_info['message']}")
            approved=input("请输入y确认，否则取消：").strip().lower()=="y"
            current_input=Command(resume=approved)


if __name__ == "__main__":
    run_cli()

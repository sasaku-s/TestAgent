"""
【模块 6：命令行交互入口 main.py】
把知识库增量同步、多轮对话循环、用户切换与高危操作人工审批串起来。

运行方式：
    python main.py
    python main.py --config ./workspace.yaml
"""

import argparse
import os
import sys

from langgraph.types import Command


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="通用 Agentic RAG 命令行助手")
    parser.add_argument(
        "--config",
        dest="workspace_config",
        default="",
        help="指定 workspace.yaml 档案路径（覆盖默认配置与 WORKSPACE_CONFIG 环境变量）",
    )
    return parser.parse_args()


# 必须在导入 config / agent 之前解析 --config 并注入环境变量
_ARGS = _parse_args()
if _ARGS.workspace_config:
    os.environ["WORKSPACE_CONFIG"] = _ARGS.workspace_config

from agent import chat_turn_stream  # noqa: E402
from config import EMBED_PROVIDER, EXTERNAL_DATABASES, RERANK_PROVIDER, STORAGE_BACKEND, WORKSPACE_NAME  # noqa: E402
from core import webswitch  # noqa: E402
from core.storage import get_document_store  # noqa: E402


# ==================== 【块 1】启动时自动增量同步知识库 ====================
def startup_sync() -> None:
    print(f"正在检查并增量同步知识库「{WORKSPACE_NAME}」...")
    stats = get_document_store().sync()
    print(
        f"同步完成！新增/更新 {stats['updated_files']} 篇，"
        f"跳过未改动 {stats['skipped_files']} 篇，"
        f"清理已删除 {stats['deleted_files']} 篇，"
        f"当前库内共 {stats['total_chunks']} 个知识块，"
        f"结构化数据表 {stats.get('total_tables', 0)} 张。\n"
    )


# ==================== 【块 2】主交互循环（支持切换用户与人工审批） ====================
def run_cli() -> None:
    startup_sync()

    user_id = "alice"
    thread_id = f"session-{user_id}"

    ext_names = ", ".join(db["name"] for db in EXTERNAL_DATABASES) or "无"
    print("=" * 60)
    print(f"{WORKSPACE_NAME}（LangGraph Agentic RAG）已启动")
    print(f"后端：{STORAGE_BACKEND} | Embedding：{EMBED_PROVIDER} | Rerank：{RERANK_PROVIDER} | 外部库：{ext_names}")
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

        current_input: str | Command = text
        while True:
            interrupt_info = None
            printed_prefix = False

            for event in chat_turn_stream(
                user_id=user_id,
                thread_id=thread_id,
                user_input=current_input,
            ):
                etype = event["type"]
                if etype == "tool":
                    print(f"\n[正在调用工具: {event['name']}...]", flush=True)
                elif etype == "token":
                    if not printed_prefix:
                        print("\nAI:", end="", flush=True)
                        printed_prefix = True
                    print(event["content"], end="", flush=True)
                elif etype == "interrupt":
                    interrupt_info = event["info"]

            if printed_prefix:
                print()

            if interrupt_info is None:
                break

            print(f"\n[系统暂停等待审批]{interrupt_info['message']}")
            approved = input("请输入y确认，否则取消：").strip().lower() == "y"
            current_input = Command(resume=approved)


if __name__ == "__main__":
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8")
    run_cli()

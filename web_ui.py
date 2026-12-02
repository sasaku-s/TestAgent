"""
【模块 7：Streamlit 可视化前端 web_ui.py】
直接复用 agent.chat_turn_stream、webswitch 与 core.storage.get_document_store：
1. 启动预热（@st.cache_resource）避免重复同步与并发冷启动竞态
2. 侧边栏：多租户 user_id 切换、受控联网开关、多格式文档上传与管理、导出文档下载
3. 主聊天区：st.status 折叠工具轨迹（含 CRAG 自动改写重搜）+ 流式打字机输出
4. 高危操作审批卡片：响应 LangGraph interrupt() 并通过 Command(resume=...) 续跑
"""

from pathlib import Path
import time

import streamlit as st
from langgraph.types import Command

from agent import chat_turn_stream
from config import (
    EMBED_PROVIDER,
    RERANK_PROVIDER,
    STORAGE_BACKEND,
    SUPPORTED_EXTS,
    UPLOAD_DIR,
    WORKSPACE_NAME,
)
from core import exporter, webswitch
from core.storage import get_document_store
from core.tabular import get_data_manager

st.set_page_config(page_title=WORKSPACE_NAME, page_icon="📚", layout="wide")


# ==================== 【块 1】启动预热（进程级只同步一次） ====================
@st.cache_resource
def init_kb() -> dict:
    return get_document_store().sync()


init_kb()

if "histories" not in st.session_state:
    st.session_state.histories = {}
if "pending_interrupt" not in st.session_state:
    st.session_state.pending_interrupt = {}


# ==================== 【块 2】左侧边栏：多租户、联网开关、文档上传 ====================
with st.sidebar:
    st.header("⚙️ 控制台")
    st.caption(f"存储：`{STORAGE_BACKEND}` | Embed：`{EMBED_PROVIDER}` | Rerank：`{RERANK_PROVIDER}`")

    # 1) 多租户切换
    preset = st.selectbox("当前用户（多租户隔离）", ["alice", "bob", "自定义..."])
    if preset == "自定义...":
        user_id = st.text_input("输入自定义 user_id", value="charlie").strip() or "default"
    else:
        user_id = preset
    thread_id = f"web-{user_id}"

    st.divider()

    # 2) 受控联网开关
    st.subheader("🌐 受控联网开关")
    if webswitch.is_on(user_id):
        left_min = int((webswitch.until(user_id) - time.time()) / 60) + 1
        st.success(f"当前状态：已开启（约 {left_min} 分钟后自动关闭）")
        if st.button("立即关闭联网", use_container_width=True):
            webswitch.set_minutes(user_id, 0)
            st.rerun()
    else:
        st.info("当前状态：已关闭（模型无法自行开启）")
        if st.button("开启联网 60 分钟", use_container_width=True):
            webswitch.set_minutes(user_id, 60)
            st.rerun()

    st.divider()

    # 3) 多格式文档上传
    st.subheader("📄 上传多格式文档")
    allowed_types = [ext.lstrip(".") for ext in sorted(SUPPORTED_EXTS)]
    uploaded_files = st.file_uploader(
        "支持 .md / .txt / .pdf / .docx / .xlsx / .csv",
        type=allowed_types,
        accept_multiple_files=True,
    )
    if uploaded_files and st.button("保存并同步上传文档", type="primary", use_container_width=True):
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        saved_names = []
        for uf in uploaded_files:
            safe_name = Path(uf.name).name
            (UPLOAD_DIR / safe_name).write_bytes(uf.getvalue())
            saved_names.append(safe_name)
        stats = get_document_store().sync()
        st.toast(
            f"已保存 {len(saved_names)} 个文件 | 更新 {stats['updated_files']} 篇，失败 {stats.get('failed_files', 0)} 篇"
        )
        st.rerun()

    # 已上传文件列表与删除
    if UPLOAD_DIR.exists():
        existing_uploads = sorted(p for p in UPLOAD_DIR.iterdir() if p.is_file())
        if existing_uploads:
            with st.expander(f"已上传文档（{len(existing_uploads)}）", expanded=False):
                for fp in existing_uploads:
                    c1, c2 = st.columns([4, 1])
                    c1.caption(fp.name)
                    if c2.button("删", key=f"del_{fp.name}"):
                        fp.unlink(missing_ok=True)
                        get_document_store().sync()
                        st.rerun()

    st.divider()

    # 4) 手动全量增量同步
    if st.button("🔄 重新同步知识库", use_container_width=True):
        stats = get_document_store().sync()
        st.toast(
            f"同步完成：更新 {stats['updated_files']}，跳过 {stats['skipped_files']}，"
            f"删除 {stats['deleted_files']}，总块数 {stats['total_chunks']}，数据表 {stats.get('total_tables', 0)} 张"
        )

    # 4.5) 已接入结构化数据表概览
    tables_info = get_data_manager().list_tables()
    with st.expander(f"📊 结构化数据表（{len(tables_info)}）", expanded=False):
        if not tables_info:
            st.caption("暂无本地表格或外部数据库表")
        else:
            for item in tables_info:
                cnt_label = f"{item['row_count']} 行" if item["row_count"] is not None else "外部库"
                st.caption(f"[{item['source']}] `{item['table_name']}`（{cnt_label}）")

    # 5) 已导出文档下载区（按 user_id 隔离）
    st.divider()
    st.subheader("📥 已导出文档")
    exports = exporter.list_exports(user_id)
    if not exports:
        st.caption("暂无导出文档（可在对话中说“帮我整理并导出成 Word / PDF”）")
    else:
        for fp in exports:
            c1, c2 = st.columns([4, 1])
            c1.download_button(
                label=f"⬇ {fp.name}",
                data=fp.read_bytes(),
                file_name=fp.name,
                key=f"dl_{fp.name}",
                use_container_width=True,
            )
            if c2.button("删", key=f"del_exp_{fp.name}"):
                fp.unlink(missing_ok=True)
                st.rerun()


# ==================== 【块 3】主聊天区与流式消费 ====================
st.title(f"📚 {WORKSPACE_NAME}")
st.caption(
    f"当前用户：`{user_id}`  |  会话线程：`{thread_id}`  |  混合检索 + Rerank + CRAG + 长期记忆"
)

history = st.session_state.histories.setdefault(user_id, [])

for msg in history:
    with st.chat_message(msg["role"]):
        if msg.get("tools"):
            with st.expander(f"🔧 检索与工具调用轨迹（{len(msg['tools'])} 步）", expanded=False):
                for t in msg["tools"]:
                    st.write(f"▶ `{t}`")
        st.markdown(msg["content"])


def _run_stream(user_input: str | Command) -> None:
    """消费 chat_turn_stream，实时展示工具状态、流式正文与 interrupt 审批。"""
    tools_used: list[str] = []
    full_text = ""
    interrupted = False

    with st.chat_message("assistant"):
        status_box = st.status("Agent 思考与检索中...", expanded=True)
        placeholder = st.empty()

        for event in chat_turn_stream(user_id, thread_id, user_input):
            etype = event.get("type")
            if etype == "tool":
                name = event["name"]
                tools_used.append(name)
                status_box.write(f"▶ 调用：`{name}`")
            elif etype == "token":
                full_text += event["content"]
                placeholder.markdown(full_text + "▌")
            elif etype == "interrupt":
                st.session_state.pending_interrupt[user_id] = event["info"]
                interrupted = True
                break

        if tools_used:
            status_box.update(
                label=f"已完成 {len(tools_used)} 次工具/检索调用",
                state="complete",
                expanded=False,
            )
        else:
            status_box.update(label="直接回答", state="complete", expanded=False)

        if full_text:
            placeholder.markdown(full_text)
            history.append({"role": "assistant", "content": full_text, "tools": tools_used})

    if interrupted or "export_document_tool" in tools_used:
        st.rerun()


# ==================== 【块 4】高危操作 interrupt() 审批卡片 ====================
pending = st.session_state.pending_interrupt.get(user_id)
if pending:
    with st.container(border=True):
        st.warning(
            f"⚠️ **高危操作确认**：{pending.get('action', '敏感操作')}\n\n"
            f"- 影响条数：{pending.get('count', '未知')}\n"
            f"- 说明：{pending.get('reason', pending.get('message', '请确认是否继续执行'))}"
        )
        col1, col2 = st.columns(2)
        if col1.button("✅ 确认清空", type="primary", use_container_width=True):
            st.session_state.pending_interrupt[user_id] = None
            _run_stream(Command(resume=True))
            st.rerun()
        if col2.button("❌ 取消", use_container_width=True):
            st.session_state.pending_interrupt[user_id] = None
            _run_stream(Command(resume=False))
            st.rerun()


if prompt := st.chat_input(
    "输入你的问题（如有待审批操作请先点击上方按钮）",
    disabled=bool(pending),
):
    history.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    _run_stream(prompt)

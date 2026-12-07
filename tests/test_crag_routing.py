"""
【CRAG 图路由批内短路修正单元测试 tests/test_crag_routing.py】
覆盖 route_after_tools 汇总整个工具批次的行为：
1. 批次内任一 search_knowledge_base 高分命中 -> 回 model；
2. 批次内检索低分且无其他成功结果 -> rewrite 改写重搜；
3. 并行批次中检索低分但 SQL 工具已成功返回非空结果 -> 回 model（不再空转 CRAG）；
4. SQL 返回 0 行或被拦截时，检索低分仍触发 rewrite；
5. crag_retries 耗尽后一律回 model。

运行方式：
    python -m unittest tests.test_crag_routing -v
"""

import importlib
import logging
import os
import sys
import tempfile
import unittest
from pathlib import Path

from langchain_core.messages import AIMessage, ToolMessage

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

AIMSG = AIMessage(
    content="",
    tool_calls=[{"id": "t1", "name": "search_knowledge_base", "args": {"query": "测试"}}],
)


def _close_agent_resources() -> None:
    if "agent" in sys.modules and hasattr(sys.modules["agent"], "_CHECKPOINT_CONN"):
        try:
            sys.modules["agent"]._CHECKPOINT_CONN.close()
        except Exception:
            pass
    root_logger = logging.getLogger()
    for h in list(root_logger.handlers):
        if isinstance(h, logging.FileHandler):
            root_logger.removeHandler(h)
            try:
                h.close()
            except Exception:
                pass


def _load_agent(extra_env: dict[str, str], tmp_dir: str):
    """在隔离环境变量下重新加载 config 与 agent，返回 agent 模块。"""
    _close_agent_resources()
    base_env = {
        "LLM_API_KEY": "sk-test-main",
        "LLM_BASE_URL": "https://api.example.com/v1",
        "LLM_MODEL": "main-chat-model",
        "EMBED_PROVIDER": "local",
        "RERANK_PROVIDER": "api",
        "RERANK_API_BASE": "https://api.example.com/v1/rerank",
        "RERANK_API_KEY": "sk-test-rerank",
        "RERANK_MODEL": "BAAI/bge-reranker-v2-m3",
        "STORAGE_DIR": tmp_dir,
        "ENV_FILE": str(Path(tmp_dir) / "nonexistent.env"),
        "WORKSPACE_CONFIG": "",
    }
    base_env.update(extra_env)
    saved = {}
    all_keys = set(base_env) | {
        "FAST_LLM_MODEL", "FAST_LLM_BASE_URL", "FAST_LLM_API_KEY", "FAST_LLM_TIMEOUT",
        "CRAG_MIN_SCORE", "CRAG_MAX_RETRIES", "COMPRESS_ASYNC_ENABLED",
    }
    for k in all_keys:
        saved[k] = os.environ.get(k)
        if k in base_env:
            os.environ[k] = base_env[k]
        else:
            os.environ.pop(k, None)

    try:
        for mod_name in ["config", "core.http_client", "core.embedder", "core.reranker",
                         "core.webswitch", "tools.memory", "tools", "agent"]:
            if mod_name in sys.modules:
                importlib.reload(sys.modules[mod_name])
            else:
                importlib.import_module(mod_name)
        return sys.modules["agent"]
    finally:
        for k, prev in saved.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev


def _kb_tool_msg(tool_call_id: str, short_circuited=False, max_rerank=None, hit_count=3, max_rrf=0.5):
    artifact = {"hit_count": hit_count, "max_rrf_score": max_rrf}
    if short_circuited:
        artifact["short_circuited"] = True
    if max_rerank is not None:
        artifact["max_rerank_score"] = max_rerank
    return ToolMessage(
        content="检索结果若干",
        tool_call_id=tool_call_id,
        name="search_knowledge_base",
        artifact=artifact,
    )


def _sql_tool_msg(name: str, content: str, tool_call_id: str) -> ToolMessage:
    return ToolMessage(content=content, tool_call_id=tool_call_id, name=name)


class TestRouteAfterTools(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.agent = _load_agent({}, self.tmp.name)

    def tearDown(self):
        _close_agent_resources()
        self.tmp.cleanup()

    def _route(self, tool_msgs, crag_retries: int = 0):
        return self.agent.route_after_tools({
            "messages": [AIMSG] + tool_msgs,
            "crag_retries": crag_retries,
        })

    def test_any_good_hit_routes_model(self):
        """批次内任一检索高分命中即回 model。"""
        msgs = [
            _kb_tool_msg("t1", max_rerank=0.05),
            _kb_tool_msg("t2", max_rerank=0.55),
        ]
        self.assertEqual(self._route(msgs), "model")

    def test_single_bad_hit_routes_rewrite(self):
        msgs = [_kb_tool_msg("t1", max_rerank=0.05)]
        self.assertEqual(self._route(msgs), "rewrite")

    def test_sql_success_overrides_bad_kb(self):
        """并行批次：检索低分但 SQL 已成功返回非空结果，直接回 model。"""
        msgs = [
            _kb_tool_msg("t1", max_rerank=0.05),
            _sql_tool_msg("query_data_table", "查询结果（数据源：`erpp`，返回 3 行）：\n\n| col |", "t2"),
        ]
        self.assertEqual(self._route(msgs), "model")

    def test_describe_success_overrides_bad_kb(self):
        msgs = [
            _kb_tool_msg("t1", max_rerank=0.05),
            _sql_tool_msg("describe_table", "▶ 数据源：`erpp` | 表名：`contracts` ...", "t2"),
        ]
        self.assertEqual(self._route(msgs), "model")

    def test_sql_zero_rows_still_rewrites(self):
        msgs = [
            _kb_tool_msg("t1", max_rerank=0.05),
            _sql_tool_msg("query_data_table", "查询成功（数据源：`erpp`），但没有命中任何记录（0 行）。", "t2"),
        ]
        self.assertEqual(self._route(msgs), "rewrite")

    def test_sql_blocked_still_rewrites(self):
        msgs = [
            _kb_tool_msg("t1", max_rerank=0.05),
            _sql_tool_msg("query_data_table", "SQL 执行被拦截或出错：禁止访问表 salaries", "t2"),
        ]
        self.assertEqual(self._route(msgs), "rewrite")

    def test_describe_denied_still_rewrites(self):
        """describe_table 批量失败文案（表 \`salaries\`：无权访问）不算成功，低分检索仍触发改写。"""
        msgs = [
            _kb_tool_msg("t1", max_rerank=0.05),
            _sql_tool_msg("describe_table", "表 `salaries`：无权访问（在数据源 `erpp` 中未找到表 `salaries`，或该表无权访问。）", "t2"),
        ]
        self.assertEqual(self._route(msgs), "rewrite")

    def test_list_empty_workspace_still_rewrites(self):
        """list_data_tables 空库文案不算成功，低分检索仍触发改写。"""
        msgs = [
            _kb_tool_msg("t1", max_rerank=0.05),
            _sql_tool_msg("list_data_tables", "当前没有可用的结构化数据表。", "t2"),
        ]
        self.assertEqual(self._route(msgs), "rewrite")

    def test_list_keyword_miss_still_rewrites(self):
        """list_data_tables 关键词未命中文案不算成功，低分检索仍触发改写。"""
        msgs = [
            _kb_tool_msg("t1", max_rerank=0.05),
            _sql_tool_msg(
                "list_data_tables",
                "未找到包含关键词 `xx单` 的数据表（该表可能不存在或未开放访问权限）。当前可用数据表 共 2 张：`contracts`、`employees`。请勿重复换关键词试探。",
                "t2",
            ),
        ]
        self.assertEqual(self._route(msgs), "rewrite")

    def test_list_lookup_fail_still_rewrites(self):
        msgs = [
            _kb_tool_msg("t1", max_rerank=0.05),
            _sql_tool_msg("list_data_tables", "列出数据表失败：未配置的数据源 'erp9'。", "t2"),
        ]
        self.assertEqual(self._route(msgs), "rewrite")

    def test_mixed_batch_describe_partial_success_routes_model(self):
        """批量 describe 一张禁用一张成功：整体算成功，回 model。"""
        msgs = [
            _kb_tool_msg("t1", max_rerank=0.05),
            _sql_tool_msg(
                "describe_table",
                "表 `salaries`：无权访问（...）\n\n▶ 数据源：`erpp` | 表名：`contracts` | 总行数：10",
                "t2",
            ),
        ]
        self.assertEqual(self._route(msgs), "model")

    def test_list_tables_success_overrides_bad_kb(self):
        msgs = [
            _kb_tool_msg("t1", max_rerank=0.05),
            _sql_tool_msg("list_data_tables", "- [erpp] `contracts`（10 行）\n  字段：id(INTEGER)", "t2"),
        ]
        self.assertEqual(self._route(msgs), "model")

    def test_retries_exhausted_routes_model(self):
        msgs = [_kb_tool_msg("t1", max_rerank=0.05)]
        self.assertEqual(self._route(msgs, crag_retries=1), "model")

    def test_no_tool_messages_routes_model(self):
        self.assertEqual(self._route([]), "model")

    def test_short_circuit_flag_routes_model(self):
        msgs = [_kb_tool_msg("t1", short_circuited=True)]
        self.assertEqual(self._route(msgs), "model")

    def test_zero_hit_routes_rewrite(self):
        msgs = [_kb_tool_msg("t1", hit_count=0, max_rrf=None)]
        self.assertEqual(self._route(msgs), "rewrite")


if __name__ == "__main__":
    unittest.main()

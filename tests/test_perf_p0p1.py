"""
【P0+P1 在线性能优化确定性单元测试 tests/test_perf_p0p1.py】
覆盖三项验收要求：
1. HTTP 连接池复用：模块导入时不创建客户端；API 模式下 embed_docs / embed_query / rerank_hits 复用同一 httpx.Client；Rerank 异常仍自动降级 RRF。
2. 快慢模型分流：未配置 FAST_LLM_* 时复用 base_llm；显式配置后 compress_context / rewrite_and_rescan / remember_user_fact 路由到 fast_llm。
3. Prompt Cache 分层：单条 SystemMessage 以 BASE_SYSTEM_PROMPT 严格居首；runtime 上下文紧随其后；crag_note 挂载到当前轮检索 ToolMessage 槽位，不产生连续 user 角色、不破坏历史前缀或污染 state["messages"]。
4. 流式观测：显式开启 stream_usage，聚合后的流式 chunk 仍能提取并记录 input/cached_tokens。

运行方式：
    python -m unittest tests.test_perf_p0p1 -v
"""

import importlib
import logging
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, SystemMessage, ToolMessage

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))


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


def _load_isolated_modules(extra_env: dict[str, str], tmp_dir: str, include_agent: bool = True):
    """在隔离环境变量下重新加载 config / http_client / embedder / reranker / agent。"""
    _close_agent_resources()
    base_env = {
        "LLM_API_KEY": "sk-test-main",
        "LLM_BASE_URL": "https://api.example.com/v1",
        "LLM_MODEL": "main-chat-model",
        "EMBED_PROVIDER": "api",
        "EMBED_API_BASE": "https://api.example.com/v1",
        "EMBED_API_KEY": "sk-test-embed",
        "EMBED_MODEL": "BAAI/bge-m3",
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
        "FAST_LLM_MODEL",
        "FAST_LLM_BASE_URL",
        "FAST_LLM_API_KEY",
        "FAST_LLM_TIMEOUT",
        "LLM_STREAM_USAGE",
        "DEEPSEEK_API_KEY",
    }
    for k in all_keys:
        saved[k] = os.environ.get(k)
        if k in base_env:
            os.environ[k] = base_env[k]
        else:
            os.environ.pop(k, None)

    try:
        mod_names = [
            "config",
            "core.http_client",
            "core.embedder",
            "core.reranker",
        ]
        if include_agent:
            mod_names.extend(["core.webswitch", "tools.memory", "tools", "agent"])
        for mod_name in mod_names:
            if mod_name in sys.modules:
                importlib.reload(sys.modules[mod_name])
            else:
                importlib.import_module(mod_name)
        return (
            sys.modules["config"],
            sys.modules["core.http_client"],
            sys.modules["core.embedder"],
            sys.modules["core.reranker"],
            sys.modules.get("agent"),
        )
    finally:
        for k, prev in saved.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev


class TestHttpClientPooling(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)

    def tearDown(self) -> None:
        if "core.http_client" in sys.modules:
            sys.modules["core.http_client"].reset_http_clients()
        _close_agent_resources()
        self.tmp.cleanup()

    def test_lazy_init_and_shared_client_across_embed_and_rerank(self) -> None:
        _, http_client, embedder, reranker, _ = _load_isolated_modules({}, self.tmp.name, include_agent=False)
        http_client.reset_http_clients()
        self.assertIsNone(http_client._client, "模块导入与重置后不应提前创建 httpx.Client")

        seen_clients = []

        def fake_post(self_client, url, headers=None, json=None, **kwargs):
            seen_clients.append(self_client)
            resp = MagicMock()
            resp.raise_for_status.return_value = None
            if url.endswith("/embeddings"):
                inputs = json["input"]
                resp.json.return_value = {
                    "data": [{"index": i, "embedding": [0.1, 0.2]} for i in range(len(inputs))]
                }
            else:
                resp.json.return_value = {
                    "results": [
                        {"index": 1, "relevance_score": 0.91},
                        {"index": 0, "relevance_score": 0.42},
                    ]
                }
            return resp

        with patch("httpx.Client.post", autospec=True, side_effect=fake_post):
            docs_vecs = embedder.embed_docs(["doc a", "doc b"])
            q_vec = embedder.embed_query("query a")
            reranked = reranker.rerank_hits(
                "query a",
                [{"content": "c0", "source": "a.md"}, {"content": "c1", "source": "b.md"}],
                top_k=2,
            )

        self.assertEqual(len(docs_vecs), 2)
        self.assertEqual(q_vec, [0.1, 0.2])
        self.assertEqual([r["content"] for r in reranked], ["c1", "c0"])
        self.assertEqual(len(seen_clients), 3)
        self.assertIs(seen_clients[0], seen_clients[1])
        self.assertIs(seen_clients[1], seen_clients[2])
        self.assertIs(seen_clients[0], http_client.get_http_client())

        first_client = http_client.get_http_client()
        http_client.reset_http_clients()
        self.assertTrue(first_client.is_closed)
        second_client = http_client.get_http_client()
        self.assertIsNot(first_client, second_client)

    def test_rerank_api_failure_falls_back_to_rrf(self) -> None:
        _, http_client, _, reranker, _ = _load_isolated_modules({}, self.tmp.name, include_agent=False)
        http_client.reset_http_clients()
        candidates = [{"content": "first"}, {"content": "second"}]

        with patch("httpx.Client.post", side_effect=RuntimeError("network down")):
            out = reranker.rerank_hits("q", candidates, top_k=2)

        self.assertEqual(out, candidates)


class TestFastSlowLlmSplit(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)

    def tearDown(self) -> None:
        _close_agent_resources()
        self.tmp.cleanup()

    def test_default_fallback_reuses_base_llm(self) -> None:
        cfg, _, _, _, agent = _load_isolated_modules({}, self.tmp.name)
        self.assertEqual(cfg.FAST_LLM_MODEL, cfg.LLM_MODEL)
        self.assertEqual(cfg.FAST_LLM_BASE_URL, cfg.LLM_BASE_URL)
        self.assertEqual(cfg.FAST_LLM_API_KEY, cfg.LLM_API_KEY)
        self.assertIs(agent.fast_llm, agent.base_llm)
        self.assertIs(agent.base_llm.stream_usage, True)
        self.assertIs(agent.fast_llm.stream_usage, True)

    def test_stream_usage_can_be_disabled(self) -> None:
        cfg, _, _, _, agent = _load_isolated_modules({"LLM_STREAM_USAGE": "false"}, self.tmp.name)
        self.assertFalse(cfg.LLM_STREAM_USAGE)
        self.assertIs(agent.base_llm.stream_usage, False)
        self.assertIs(agent.fast_llm.stream_usage, False)

    def test_empty_fast_timeout_uses_default_without_crash(self) -> None:
        cfg, _, _, _, agent = _load_isolated_modules({"FAST_LLM_TIMEOUT": ""}, self.tmp.name)
        self.assertFalse(cfg.FAST_LLM_TIMEOUT_EXPLICIT)
        self.assertEqual(cfg.FAST_LLM_TIMEOUT, 15.0)
        self.assertIs(agent.fast_llm, agent.base_llm)

    def test_explicit_fast_timeout_creates_separate_instance(self) -> None:
        cfg, _, _, _, agent = _load_isolated_modules({"FAST_LLM_TIMEOUT": "12.5"}, self.tmp.name)
        self.assertTrue(cfg.FAST_LLM_TIMEOUT_EXPLICIT)
        self.assertIsNot(agent.fast_llm, agent.base_llm)
        self.assertEqual(agent.fast_llm.request_timeout, 12.5)
        self.assertIs(agent.fast_llm.stream_usage, True)

    def test_explicit_fast_timeout_equal_main_reuses_base(self) -> None:
        _, _, _, _, agent = _load_isolated_modules({"FAST_LLM_TIMEOUT": "30"}, self.tmp.name)
        self.assertIs(agent.fast_llm, agent.base_llm)

    def test_explicit_fast_llm_routes_auxiliary_tasks(self) -> None:
        cfg, _, _, _, agent = _load_isolated_modules(
            {
                "FAST_LLM_MODEL": "fast-mini-model",
                "FAST_LLM_BASE_URL": "https://fast.example.com/v1",
                "FAST_LLM_API_KEY": "sk-test-fast",
                "FAST_LLM_TIMEOUT": "12.5",
            },
            self.tmp.name,
        )
        self.assertEqual(cfg.FAST_LLM_MODEL, "fast-mini-model")
        self.assertEqual(cfg.FAST_LLM_TIMEOUT, 12.5)
        self.assertIsNot(agent.fast_llm, agent.base_llm)
        self.assertEqual(agent.fast_llm.model_name, "fast-mini-model")
        self.assertEqual(agent.base_llm.model_name, "main-chat-model")

        # 1) 验证 compress_context 走 fast_llm
        mock_fast = MagicMock()
        mock_fast.invoke.return_value = AIMessage(content="压缩后的摘要")
        mock_base = MagicMock()
        long_msgs = []
        for i in range(6):
            long_msgs.append(HumanMessage(id=f"u{i}", content=f"问题{i} " + ("细节" * 1500)))
            long_msgs.append(AIMessage(id=f"a{i}", content=f"回答{i} " + ("内容" * 1500)))

        with patch.object(agent, "fast_llm", mock_fast), patch.object(agent, "base_llm", mock_base):
            res = agent.compress_context({"user_id": "alice", "messages": long_msgs, "summary": ""})
        self.assertIn("summary", res)
        self.assertEqual(mock_fast.invoke.call_count, 1)
        self.assertEqual(mock_base.invoke.call_count, 0)

        # 2) 验证 rewrite_and_rescan 走 fast_llm
        mock_fast.reset_mock()
        mock_fast.invoke.return_value = AIMessage(content="关键词A 关键词B")
        fake_store = MagicMock()
        fake_store.search.return_value = [
            {"title": "doc1", "section": "sec1", "content": "命中正文"}
        ]
        with (
            patch.object(agent, "fast_llm", mock_fast),
            patch.object(agent, "base_llm", mock_base),
            patch.object(agent, "get_document_store", return_value=fake_store),
        ):
            rw = agent.rewrite_and_rescan({"messages": [HumanMessage(content="原问题")], "crag_retries": 0})
        self.assertEqual(mock_fast.invoke.call_count, 1)
        self.assertEqual(mock_base.invoke.call_count, 0)
        self.assertIn("crag_note", rw)

        # 3) 验证 build_toolsets(fast_llm) 中的 remember_user_fact 注入了 fast_llm
        fake_mem_store = MagicMock()
        fake_mem_store.remember_smart.return_value = "ok"
        remember_tool = next(t for t in agent.CORE_TOOLS if t.name == "remember_user_fact")
        with patch("tools.memory.get_memory_store", return_value=fake_mem_store):
            out = remember_tool.func(content="偏好简洁回答", user_id="alice", kind="preference")
        self.assertEqual(out, "ok")
        self.assertIs(fake_mem_store.remember_smart.call_args.kwargs["llm"], agent.fast_llm)


class TestPromptCacheLayering(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)

    def tearDown(self) -> None:
        _close_agent_resources()
        self.tmp.cleanup()

    def test_single_system_prefix_and_crag_note_in_tool_message(self) -> None:
        _, _, _, _, agent = _load_isolated_modules({}, self.tmp.name)
        webswitch = sys.modules["core.webswitch"]

        history = [
            HumanMessage(content="第一问"),
            AIMessage(content="", tool_calls=[{"id": "tc1", "name": "search_knowledge_base", "args": {"query": "x"}}]),
            ToolMessage(content="检索结果正文", tool_call_id="tc1", name="search_knowledge_base"),
        ]

        # 场景 A：联网关、无摘要、无 CRAG
        webswitch.set_minutes("u1", 0)
        msgs_a, _, web_a = agent.build_prompt_messages(
            {"user_id": "u1", "messages": history, "summary": "", "crag_note": ""}
        )
        self.assertFalse(web_a)
        self.assertEqual(sum(isinstance(m, SystemMessage) for m in msgs_a), 1)
        self.assertTrue(msgs_a[0].content.startswith(agent.BASE_SYSTEM_PROMPT))
        self.assertIn("<web_access_status>", msgs_a[0].content)
        self.assertNotIn("<retrieval_feedback>", msgs_a[0].content)
        self.assertEqual(len(msgs_a), 1 + len(history))

        # 场景 B：联网开 + 有摘要 + 有 CRAG 反馈
        webswitch.set_minutes("u1", 30)
        msgs_b, _, web_b = agent.build_prompt_messages(
            {
                "user_id": "u1",
                "messages": history,
                "summary": "此前讨论了采购制度",
                "crag_note": "补充检索块内容",
            }
        )
        self.assertTrue(web_b)
        self.assertEqual(sum(isinstance(m, SystemMessage) for m in msgs_b), 1)
        self.assertTrue(msgs_b[0].content.startswith(agent.BASE_SYSTEM_PROMPT))
        self.assertIn("<web_access_status>", msgs_b[0].content)
        self.assertIn("<conversation_summary>", msgs_b[0].content)
        self.assertNotIn("<retrieval_feedback>", msgs_b[0].content)
        # crag_note 挂载在当前轮检索 ToolMessage 内，消息数量不变、不产生尾部 Human
        self.assertEqual(len(msgs_b), len(msgs_a))
        tool_msg = next(m for m in msgs_b if isinstance(m, ToolMessage) and m.tool_call_id == "tc1")
        self.assertIn("检索结果正文", tool_msg.content)
        self.assertIn("<retrieval_feedback>", tool_msg.content)
        self.assertIn("补充检索块内容", tool_msg.content)
        # 原 state 消息对象未被原地改写
        self.assertEqual(history[2].content, "检索结果正文")
        self.assertEqual(len(history), 3)

        # 与同一状态无 crag_note 相比，除目标 ToolMessage 内容外逐条一致
        msgs_no_crag, _, _ = agent.build_prompt_messages(
            {"user_id": "u1", "messages": history, "summary": "此前讨论了采购制度", "crag_note": ""}
        )
        self.assertEqual(len(msgs_b), len(msgs_no_crag))
        for with_note, without_note in zip(msgs_b, msgs_no_crag):
            if isinstance(with_note, ToolMessage) and with_note.tool_call_id == "tc1":
                self.assertNotEqual(with_note.content, without_note.content)
            else:
                self.assertEqual(with_note.model_dump(), without_note.model_dump())

    def test_crag_note_slot_stable_across_followup_sql_tool(self) -> None:
        _, _, _, _, agent = _load_isolated_modules({}, self.tmp.name)
        sys.modules["core.webswitch"].set_minutes("u1", 0)
        history = [
            HumanMessage(content="按制度筛出超标台账"),
            AIMessage(content="", tool_calls=[{"id": "tc1", "name": "search_knowledge_base", "args": {"query": "阈值"}}]),
            ToolMessage(content="检索结果：单笔限额 5 万元", tool_call_id="tc1", name="search_knowledge_base"),
            AIMessage(content="", tool_calls=[{"id": "tc2", "name": "list_data_tables", "args": {}}]),
            ToolMessage(content="表清单：purchase", tool_call_id="tc2", name="list_data_tables"),
        ]
        state = {"user_id": "u1", "messages": history, "summary": "", "crag_note": "补充阈值口径"}

        msgs, _, _ = agent.build_prompt_messages(state)
        # crag_note 固定挂在 search ToolMessage，后续 SQL 工具步骤不会把反馈推到尾部
        self.assertIsInstance(msgs[-1], ToolMessage)
        self.assertEqual(msgs[-1].name, "list_data_tables")
        self.assertNotIn("<retrieval_feedback>", msgs[-1].content)
        search_tool = next(m for m in msgs if isinstance(m, ToolMessage) and m.tool_call_id == "tc1")
        self.assertIn("<retrieval_feedback>", search_tool.content)
        self.assertIn("补充阈值口径", search_tool.content)
        self.assertEqual(len(msgs), 1 + len(history))

        # 多步前后，检索 ToolMessage 及其之前的消息前缀保持逐字节一致
        msgs_before_sql, _, _ = agent.build_prompt_messages(
            {"user_id": "u1", "messages": history[:3], "summary": "", "crag_note": "补充阈值口径"}
        )
        for before, after in zip(msgs_before_sql, msgs[: len(msgs_before_sql)]):
            self.assertEqual(before.model_dump(), after.model_dump())

    def test_crag_note_fallback_merges_trailing_human(self) -> None:
        _, _, _, _, agent = _load_isolated_modules({}, self.tmp.name)
        sys.modules["core.webswitch"].set_minutes("u1", 0)
        history = [
            HumanMessage(content="第一问"),
            AIMessage(content="第一答"),
            HumanMessage(content="当前问题"),
        ]
        msgs, _, _ = agent.build_prompt_messages(
            {"user_id": "u1", "messages": history, "summary": "", "crag_note": "无检索工具时的补充"}
        )
        self.assertEqual(len(msgs), 1 + len(history))
        self.assertIsInstance(msgs[-1], HumanMessage)
        self.assertIn("当前问题", msgs[-1].content)
        self.assertIn("<retrieval_feedback>", msgs[-1].content)
        self.assertFalse(isinstance(msgs[-2], HumanMessage) and isinstance(msgs[-1], HumanMessage))
        self.assertEqual(history[-1].content, "当前问题")

    def test_crag_note_fallback_appends_untrusted_tail(self) -> None:
        _, _, _, _, agent = _load_isolated_modules({}, self.tmp.name)
        sys.modules["core.webswitch"].set_minutes("u1", 0)
        history = [AIMessage(content="已有回答")]
        msgs, _, _ = agent.build_prompt_messages(
            {"user_id": "u1", "messages": history, "summary": "", "crag_note": "孤立补充"}
        )
        self.assertIsInstance(msgs[-1], HumanMessage)
        self.assertIn("不可信参考数据", msgs[-1].content)
        self.assertIn("<retrieval_feedback>", msgs[-1].content)
        self.assertEqual(len(history), 1)

    def test_extract_cache_metrics_and_call_model_log(self) -> None:
        _, _, _, _, agent = _load_isolated_modules({}, self.tmp.name)
        reply = AIMessage(
            content="回答完成",
            usage_metadata={
                "input_tokens": 1200,
                "output_tokens": 50,
                "total_tokens": 1250,
                "input_token_details": {"cache_read": 1024},
            },
            response_metadata={
                "token_usage": {
                    "prompt_tokens": 1200,
                    "prompt_cache_hit_tokens": 1024,
                    "prompt_tokens_details": {"cached_tokens": 1024},
                }
            },
        )
        self.assertEqual(agent._extract_cache_metrics(reply), (1200, 1024))

        reply_ds = AIMessage(
            content="ok",
            response_metadata={"token_usage": {"prompt_tokens": 800, "prompt_cache_hit_tokens": 640}},
        )
        self.assertEqual(agent._extract_cache_metrics(reply_ds), (800, 640))

        mock_llm = MagicMock()
        mock_llm.invoke.return_value = reply
        with patch.object(agent, "llm_core", mock_llm), self.assertLogs("rag_agent", level="INFO") as cm:
            out = agent.call_model(
                {
                    "user_id": "alice",
                    "messages": [HumanMessage(content="你好")],
                    "summary": "",
                    "crag_note": "补充信息",
                }
            )
        self.assertEqual(out["messages"], [reply])
        joined = "\n".join(cm.output)
        self.assertIn("cached_tokens=1024", joined)
        self.assertIn("model=main-chat-model", joined)
        self.assertIn("cost_ms=", joined)

    def test_streaming_usage_logged_from_aggregated_chunk(self) -> None:
        _, _, _, _, agent = _load_isolated_modules({}, self.tmp.name)
        # 生产入口走流式，ChatOpenAI 必须显式开启 stream_usage
        self.assertIs(agent.base_llm.stream_usage, True)
        self.assertIs(agent.fast_llm.stream_usage, True)

        streamed = AIMessageChunk(
            content="流式回答",
            usage_metadata={
                "input_tokens": 900,
                "output_tokens": 20,
                "total_tokens": 920,
                "input_token_details": {"cache_read": 768},
            },
        )
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = streamed
        with patch.object(agent, "llm_core", mock_llm), self.assertLogs("rag_agent", level="INFO") as cm:
            out = agent.call_model(
                {
                    "user_id": "alice",
                    "messages": [HumanMessage(content="你好")],
                    "summary": "",
                    "crag_note": "",
                }
            )
        self.assertEqual(out["messages"], [streamed])
        joined = "\n".join(cm.output)
        self.assertIn("input_tokens=900", joined)
        self.assertIn("cached_tokens=768", joined)


if __name__ == "__main__":
    unittest.main()

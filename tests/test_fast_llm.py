"""
【FastLLM 快慢模型分流单元测试 tests/test_fast_llm.py】
覆盖：
1. 未配置 FAST_LLM_* 时 agent.fast_llm 与 base_llm 为同一实例（零回归）；
2. 显式配置差异模型时独立实例化，且三条辅助链路（上下文压缩、CRAG 改写、长期记忆冲突消解）
   均正确路由至 fast_llm。

运行方式：
    python -m unittest tests.test_fast_llm -v
"""

import importlib
import logging
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from langchain_core.messages import AIMessage, HumanMessage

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


def _load_agent(extra_env: dict[str, str], tmp_dir: str):
    """在隔离环境变量下重新加载 config 与 agent，返回 (config, agent)。"""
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
        return sys.modules["config"], sys.modules["agent"]
    finally:
        for k, prev in saved.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev


class TestFastLlmRouting(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)

    def tearDown(self):
        _close_agent_resources()
        self.tmp.cleanup()

    def test_default_reuses_base_llm(self):
        """未配置快模型时自动回退复用主模型实例。"""
        cfg, agent = _load_agent({}, self.tmp.name)
        self.assertEqual(cfg.FAST_LLM_MODEL, cfg.LLM_MODEL)
        self.assertIs(agent.fast_llm, agent.base_llm)

    def test_explicit_config_creates_separate_instance(self):
        """同网关配置轻量快模型时创建独立实例（老板拍板口径：同一网关、最便宜模型）。"""
        cfg, agent = _load_agent(
            {"FAST_LLM_MODEL": "Qwen/Qwen2.5-7B-Instruct", "FAST_LLM_TIMEOUT": "10.0"},
            self.tmp.name,
        )
        self.assertEqual(cfg.FAST_LLM_MODEL, "Qwen/Qwen2.5-7B-Instruct")
        self.assertEqual(cfg.FAST_LLM_BASE_URL, cfg.LLM_BASE_URL)
        self.assertIsNot(agent.fast_llm, agent.base_llm)
        self.assertNotEqual(agent.fast_llm.model_name, agent.base_llm.model_name)

    def test_compression_routes_to_fast_llm(self):
        """上下文滚动摘要压缩链路使用 fast_llm。"""
        _, agent = _load_agent({"FAST_LLM_MODEL": "Qwen/Qwen2.5-7B-Instruct"}, self.tmp.name)
        with patch.object(agent, "compress_messages") as mock_compress:
            mock_compress.return_value = ([], "新摘要", [])
            agent._run_sync_compression({
                "user_id": "u1",
                "messages": [HumanMessage(content="你好")],
                "summary": "",
            })
            _, kwargs = mock_compress.call_args
            self.assertIs(kwargs.get("llm"), agent.fast_llm)

    def test_rewrite_routes_to_fast_llm(self):
        """CRAG 改写重搜链路使用 fast_llm。"""
        _, agent = _load_agent({"FAST_LLM_MODEL": "Qwen/Qwen2.5-7B-Instruct"}, self.tmp.name)
        fast_stub = MagicMock(return_value=AIMessage(content="关键词A 关键词B"))
        mock_store = MagicMock()
        mock_store.search.return_value = []
        with patch.object(agent, "fast_llm", fast_stub), \
             patch.object(agent, "get_document_store", return_value=mock_store):
            result = agent.rewrite_and_rescan({
                "user_id": "u1",
                "messages": [HumanMessage(content="那台设备多少钱？")],
                "crag_retries": 0,
            })
        fast_stub.invoke.assert_called_once()
        self.assertEqual(result["crag_retries"], 1)

    def test_memory_conflict_routes_to_fast_llm(self):
        """长期记忆写入/冲突消解链路使用 fast_llm（build_toolsets 注入）。"""
        _, agent = _load_agent({"FAST_LLM_MODEL": "Qwen/Qwen2.5-7B-Instruct"}, self.tmp.name)

        from tools import memory as memory_mod

        captured = {}
        mock_store = MagicMock()

        def fake_remember_smart(user_id, content, kind, llm):
            captured["llm"] = llm
            return "ok"

        mock_store.remember_smart.side_effect = fake_remember_smart
        tool = next(t for t in agent.TOOLS if t.name == "remember_user_fact")
        with patch.object(memory_mod, "get_memory_store", return_value=mock_store):
            tool.func(content="我喜欢红茶", user_id="u1", kind="fact")
        self.assertIs(captured["llm"], agent.fast_llm)

    def test_model_unit_price_longest_key_first(self):
        """_model_unit_price 应按 key 长度降序匹配，避免短前缀抢先吞掉精确模型名。"""
        from evals.bench_perf_p0p1 import _model_unit_price

        self.assertEqual(_model_unit_price("deepseek-ai/DeepSeek-V4.1-Flash"), (1.0, 4.0))
        self.assertEqual(_model_unit_price("Pro/Qwen/Qwen2.5-7B-Instruct"), (0.0, 0.0))
        self.assertEqual(_model_unit_price("Qwen/Qwen2.5-7B-Instruct"), (0.35, 0.35))


if __name__ == "__main__":
    unittest.main()

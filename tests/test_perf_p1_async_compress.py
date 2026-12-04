"""
【方案B 上下文压缩异步后置 确定性单元测试 tests/test_perf_p1_async_compress.py】
覆盖验收要求：
1. 底座实验复验：update_state(as_node="model") + RemoveMessage 后 state.next == ()、尾部新消息零丢失、下轮正常续跑。
2. 慢速 fast_llm 下前台零阻塞返回；后台压缩期间前台抢跑第 N+1 轮不丢新消息。
3. 同 thread_id 防重入；interrupt 暂停拦截；Command(resume=False) 恢复后正常压缩。
4. 流式正常跑完触发压缩；中途 break 断流不误触发。
5. LLM 异常不丢原文；硬上限 30000 字图内同步熔断；COMPRESS_ASYNC_ENABLED=false 同步回退。

运行方式：
    python -m unittest tests.test_perf_p1_async_compress -v
"""

import importlib
import logging
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, ToolMessage
from langgraph.types import Command

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))


def _close_agent_resources(agent_mod) -> None:
    if agent_mod is not None and hasattr(agent_mod, "_CHECKPOINT_CONN"):
        try:
            agent_mod._CHECKPOINT_CONN.close()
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


def _load_isolated_modules(extra_env: dict[str, str], tmp_dir: str):
    """在隔离环境变量下重新加载 config / agent（不触发真实网络）。"""
    if "agent" in sys.modules:
        _close_agent_resources(sys.modules["agent"])
    base_env = {
        "LLM_API_KEY": "sk-test-main",
        "LLM_BASE_URL": "https://api.example.com/v1",
        "LLM_MODEL": "main-chat-model",
        "EMBED_PROVIDER": "local",
        "RERANK_PROVIDER": "none",
        "TABULAR_ENABLED": "false",
        "STORAGE_DIR": tmp_dir,
        "ENV_FILE": str(Path(tmp_dir) / "nonexistent.env"),
        "WORKSPACE_CONFIG": "",
    }
    base_env.update(extra_env)

    saved = {}
    all_keys = set(base_env) | {
        "FAST_LLM_MODEL", "FAST_LLM_BASE_URL", "FAST_LLM_API_KEY",
        "FAST_LLM_TIMEOUT", "LLM_STREAM_USAGE", "DEEPSEEK_API_KEY",
        "COMPRESS_ASYNC_ENABLED", "COMPRESS_HARD_SYNC_CHARS",
    }
    for k in all_keys:
        saved[k] = os.environ.get(k)
        if k in base_env:
            os.environ[k] = base_env[k]
        else:
            os.environ.pop(k, None)

    try:
        for mod_name in ["config", "core.webswitch", "tools.memory", "tools", "agent"]:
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


class _FakeLLM:
    """确定性桩模型：返回固定 content，可注入延迟与异常，记录调用次数。"""

    def __init__(self, reply: str = "fake-reply", delay: float = 0.0, exc: Exception | None = None):
        self._reply = reply
        self._delay = delay
        self._exc = exc
        self.calls = 0
        self._lock = threading.Lock()

    def invoke(self, messages, *args, **kwargs):
        with self._lock:
            self.calls += 1
        if self._delay:
            time.sleep(self._delay)
        if self._exc is not None:
            raise self._exc
        return AIMessage(content=self._reply, id=f"fake-ai-{self.calls}")


class _ToolCallThenReplyLLM:
    """首轮返回 clear_my_memories 工具调用，见到 ToolMessage 后返回普通回复（模拟真实审批回路）。"""

    def __init__(self):
        self.invocations = 0

    def invoke(self, messages, *args, **kwargs):
        self.invocations += 1
        last = messages[-1] if messages else None
        if isinstance(last, ToolMessage):
            return AIMessage(content="main-reply", id=f"tool-ai-{self.invocations}")
        return AIMessage(
            content="",
            id=f"tc-ai-{self.invocations}",
            tool_calls=[{"name": "clear_my_memories", "args": {}, "id": f"call_{self.invocations}", "type": "tool_call"}],
        )


def _long_pair(idx: int, chars: int = 2000) -> list:
    """构造一轮长对话消息（Human + 无 tool_calls 的 AI），保证历史超阈值。"""
    filler = f"内容{idx}。" * (chars // 4)
    return [
        HumanMessage(content=f"【第{idx}轮】{filler}", id=f"h-{idx}"),
        AIMessage(content=f"【回复{idx}】{filler}", id=f"a-{idx}"),
    ]


class _AgentFixture:
    """加载隔离 agent 模块 + 打桩模型，提供若干便捷操作。"""

    def __init__(self, extra_env: dict[str, str] | None = None):
        self.tmp = tempfile.TemporaryDirectory()
        cfg, agent = _load_isolated_modules(extra_env or {}, self.tmp.name)
        self.cfg = cfg
        self.agent = agent
        self.main_llm = _FakeLLM("main-reply")
        self.summary_llm = _FakeLLM("这是滚动摘要。")
        self._patches = [
            patch.object(agent, "llm_core", self.main_llm),
            patch.object(agent, "llm_web", self.main_llm),
            patch.object(agent, "fast_llm", self.summary_llm),
        ]
        for p in self._patches:
            p.start()

    def close(self):
        for p in reversed(self._patches):
            p.stop()
        # 排空后台任务并关闭（懒加载）线程池，再关 checkpoint 连接，避免“连接关闭后写库”
        if hasattr(self.agent, "shutdown_compression_pool"):
            self.agent.shutdown_compression_pool(wait=True, timeout=10)
        _close_agent_resources(self.agent)
        self.tmp.cleanup()

    # ---------- 便捷操作 ----------
    def config(self, thread_id: str) -> dict:
        return {"configurable": {"thread_id": thread_id}}

    def seed_history(self, thread_id: str, rounds: int, pair_chars: int = 2000) -> list:
        """以 update_state 直接种入多轮长对话，返回种入后的消息列表。"""
        seeds: list = []
        for i in range(rounds):
            seeds.extend(_long_pair(i + 1, chars=pair_chars))
        seeds.append(("user", "seed-question"))
        seeds.append(AIMessage(content="seed-reply", id="a-seed"))
        self.agent.app.update_state(
            self.config(thread_id),
            values={"messages": seeds, "user_id": "tester", "crag_retries": 0, "crag_note": ""},
            as_node="model",
        )
        snap = self.agent.app.get_state(self.config(thread_id))
        return list(snap.values["messages"])

    def stats(self, thread_id: str) -> dict:
        snap = self.agent.app.get_state(self.config(thread_id))
        return {
            "next": tuple(snap.next),
            "tasks": [
                {"name": t.name, "interrupts": [getattr(i, "value", None) for i in (getattr(t, "interrupts", ()) or ())]}
                for t in (snap.tasks or ())
            ],
            "summary": snap.values.get("summary", ""),
            "messages": snap.values.get("messages", []),
            "ids": [getattr(m, "id", None) for m in snap.values.get("messages", [])],
        }


class TestFoundationStateTopology(unittest.TestCase):
    """底座实验复验：as_node='model' 提交压缩不污染 checkpoint 拓扑。"""

    def setUp(self):
        self.fx = _AgentFixture()

    def tearDown(self):
        self.fx.close()

    def test_update_state_keeps_next_empty_and_next_round_normal(self) -> None:
        agent = self.fx.agent
        config = self.fx.config("t-topo")
        agent.app.invoke(
            {"messages": [("user", "你好")], "user_id": "tester", "crag_retries": 0, "crag_note": ""},
            config=config,
        )
        snap = agent.app.get_state(config)
        ids = [getattr(m, "id", None) for m in snap.values["messages"]]

        agent.app.update_state(
            config,
            values={"summary": "底座摘要", "messages": [RemoveMessage(id=ids[0])]},
            as_node="model",
        )
        after = agent.app.get_state(config)
        self.assertEqual(tuple(after.next), ())                       # 拓扑未被污染
        self.assertEqual(after.values.get("summary"), "底座摘要")       # summary 正常落库
        self.assertEqual(len(after.values["messages"]), len(ids) - 1)  # 尾部零丢失
        self.assertNotIn(ids[0], [getattr(m, "id", None) for m in after.values["messages"]])

        # 下轮对话从 START -> compress -> model 正常执行
        res = agent.app.invoke(
            {"messages": [("user", "再来一轮")], "user_id": "tester", "crag_retries": 0, "crag_note": ""},
            config=config,
        )
        self.assertEqual(tuple(agent.app.get_state(config).next), ())
        self.assertTrue(any(getattr(m, "content", "") == "main-reply" for m in res["messages"]))


class TestAsyncCompression(unittest.TestCase):
    def setUp(self):
        self.fx = _AgentFixture()

    def tearDown(self):
        self.fx.close()

    def test_slow_fast_llm_does_not_block_front_end(self) -> None:
        agent = self.fx.agent
        self.fx.summary_llm._delay = 1.2
        self.fx.seed_history("t-blocking", 6)

        t0 = time.perf_counter()
        agent.chat_turn("tester", "t-blocking", "现在几点")
        elapsed = time.perf_counter() - t0

        # 后台摘要至少 1.2s，而前台应在远小于该值的时间内返回
        self.assertLess(elapsed, 0.8, f"前台阻塞了 {elapsed:.2f}s")

        drained = agent.wait_for_compressions(timeout=10)
        self.assertTrue(drained)
        stats = self.fx.stats("t-blocking")
        self.assertEqual(stats["summary"], "这是滚动摘要。")
        self.assertEqual(stats["next"], ())

    def test_frontend_premption_keeps_new_round_messages(self) -> None:
        agent = self.fx.agent
        self.fx.summary_llm._delay = 1.0
        msgs = self.fx.seed_history("t-preempt", 6)
        from core.compression import split_point
        cut = split_point(msgs)
        expected_removed_ids = {
            getattr(m, "id", None) for m in msgs[:cut]
        }

        agent.chat_turn("tester", "t-preempt", "触发压缩的一轮")
        # 不等待，立即抢跑下一轮（后台摘要此时仍在 sleep）
        agent.chat_turn("tester", "t-preempt", "抢跑的新消息")

        drained = agent.wait_for_compressions(timeout=10)
        self.assertTrue(drained)
        stats = self.fx.stats("t-preempt")
        contents = [getattr(m, "content", "") for m in stats["messages"]]

        # 新消息零丢失：最后四条应为「触发压缩轮的问题、回复、抢跑的问题、回复」
        self.assertEqual(contents[-4:], ["触发压缩的一轮", "main-reply", "抢跑的新消息", "main-reply"])
        # 头部旧前缀已按快照摘除，summary 正常落库，拓扑干净
        self.assertEqual(stats["summary"], "这是滚动摘要。")
        self.assertEqual(stats["next"], ())
        final_ids = set(stats["ids"])
        self.assertTrue(expected_removed_ids.isdisjoint(final_ids))

    def test_same_thread_no_reentry(self) -> None:
        agent = self.fx.agent
        self.fx.summary_llm._delay = 0.8
        self.fx.seed_history("t-reentry", 6)

        agent.chat_turn("tester", "t-reentry", "第一轮")
        # 在途期间再来一轮：阶段0 应因 inflight 而跳过（不会再提交第二个摘要任务）
        agent.chat_turn("tester", "t-reentry", "第二轮")

        self.assertTrue(agent.wait_for_compressions(timeout=10))
        time.sleep(0.2)
        # 摘要只应被调用一次：第一次回合末提交的那次
        self.assertEqual(self.fx.summary_llm.calls, 1)
        self.assertEqual(self.fx.stats("t-reentry")["next"], ())

    def test_interrupt_pause_skipped_then_resume_compresses(self) -> None:
        agent = self.fx.agent
        tool_llm = _ToolCallThenReplyLLM()
        agent.llm_core = tool_llm
        agent.llm_web = tool_llm
        self.fx.seed_history("t-interrupt", 6)

        # 第一步：触发 interrupt 挂起（非流式 invoke 正常返回，state 挂在 tools 节点）
        agent.chat_turn("tester", "t-interrupt", "清除我的记忆")
        snap = agent.app.get_state(self.fx.config("t-interrupt"))
        self.assertTrue(tuple(snap.next))
        self.assertTrue(any(getattr(t, "interrupts", None) for t in (snap.tasks or ())))

        # 挂起态：不应投递后台压缩
        agent.wait_for_compressions(timeout=0.3)
        self.assertEqual(self.fx.summary_llm.calls, 0)

        # 第二步：审批取消后回合正常结束，此时才允许后台压缩
        agent.chat_turn("tester", "t-interrupt", Command(resume=False))
        drained = agent.wait_for_compressions(timeout=10)
        self.assertTrue(drained)

        stats = self.fx.stats("t-interrupt")
        self.assertEqual(stats["summary"], "这是滚动摘要。")
        self.assertEqual(stats["next"], ())
        # 取消产生的 ToolMessage 保留在 checkpoint
        self.assertTrue(any(isinstance(m, ToolMessage) for m in stats["messages"]))

    def test_llm_failure_keeps_original_messages(self) -> None:
        agent = self.fx.agent
        self.fx.summary_llm._exc = RuntimeError("summary backend down")
        msgs = self.fx.seed_history("t-failure", 6)
        ids = [getattr(m, "id", None) for m in msgs]

        agent.chat_turn("tester", "t-failure", "触发压缩")

        drained = agent.wait_for_compressions(timeout=10)
        self.assertTrue(drained)
        stats = self.fx.stats("t-failure")
        self.assertEqual(stats["summary"], "")           # 无新摘要落库
        # 原文一条未丢（回合新增的问题与回复仍在），仅新回合追加 2 条
        self.assertEqual(len(stats["ids"]), len(ids) + 2)
        self.assertTrue(set(ids).issubset(set(stats["ids"])))
        self.assertEqual(stats["next"], ())

    def test_stream_normal_completion_triggers_compression(self) -> None:
        agent = self.fx.agent
        self.fx.seed_history("t-stream-ok", 6)

        for _ in agent.chat_turn_stream("tester", "t-stream-ok", "完整的一轮"):
            pass

        drained = agent.wait_for_compressions(timeout=10)
        self.assertTrue(drained)
        stats = self.fx.stats("t-stream-ok")
        self.assertEqual(stats["summary"], "这是滚动摘要。")
        self.assertEqual(stats["next"], ())

    def test_stream_break_does_not_trigger_compression(self) -> None:
        agent = self.fx.agent
        # 主模型改为触发工具调用，保证流中必然有可消费事件
        tool_llm = _ToolCallThenReplyLLM()
        agent.llm_core = tool_llm
        agent.llm_web = tool_llm
        self.fx.seed_history("t-stream-break", 6)

        gen = agent.chat_turn_stream("tester", "t-stream-break", "清除我的记忆")
        event = next(gen)
        self.assertEqual(event["type"], "tool")
        gen.close()  # 模拟调用方 break/close 断流

        time.sleep(0.3)
        self.assertTrue(agent.wait_for_compressions(timeout=0.2))
        self.assertEqual(self.fx.summary_llm.calls, 0)   # 未误触发后台摘要

    def test_stage2_race_with_interrupt_aborts_and_keeps_archive_clean(self) -> None:
        """阶段2 竞态：第 N 轮正常结束已投递慢速后台压缩，摘要仍在锁外运行时，
        第 N+1 轮触发 interrupt 暂停。后台醒来必须命中挂起拦截放弃提交，
        且绝不提前写归档文件；审批取消恢复后无损回到可用状态。"""
        agent = self.fx.agent
        self.fx.summary_llm._delay = 1.2
        msgs = self.fx.seed_history("t-stage2-race", 6)

        # 第 N 轮：正常结束，回合末投递后台压缩（摘要开始 1.2s 的慢速调用）
        agent.chat_turn("tester", "t-stage2-race", "触发压缩的一轮")
        time.sleep(0.2)  # 确保后台任务已进入阶段1（锁外摘要）的 sleep 中

        # 第 N+1 轮：切换主模型触发 clear_my_memories，停在 interrupt 审批态
        tool_llm = _ToolCallThenReplyLLM()
        agent.llm_core = tool_llm
        agent.llm_web = tool_llm
        agent.chat_turn("tester", "t-stage2-race", "清除我的记忆")
        snap = agent.app.get_state(self.fx.config("t-stage2-race"))
        self.assertTrue(tuple(snap.next))  # 前台已挂起

        # 后台醒来进入阶段2：必须命中 _is_suspended 放弃提交且不落归档
        self.assertTrue(agent.wait_for_compressions(timeout=10))
        archive_dir = Path(self.fx.tmp.name) / "data" / "users" / "tester" / "archive"
        if archive_dir.exists():
            self.assertEqual(list(archive_dir.glob("*.jsonl")), [], "放弃提交时不得预写归档文件")
        self.assertEqual(self.fx.summary_llm.calls, 1)

        # 审批取消恢复：无损回到可用状态（恢复轮结束后历史仍超阈值，
        # 允许其再次合法触发压缩，故不断言旧前缀仍在，只验证挂起解除与审批消息完整）
        agent.llm_core = self.fx.main_llm
        agent.llm_web = self.fx.main_llm
        agent.chat_turn("tester", "t-stage2-race", Command(resume=False))
        self.assertTrue(agent.wait_for_compressions(timeout=10))
        stats = self.fx.stats("t-stage2-race")
        self.assertEqual(stats["next"], ())
        contents = [getattr(m, "content", "") for m in stats["messages"]]
        self.assertIn("清除我的记忆", contents)          # 触发审批的用户消息仍在
        self.assertTrue(any(isinstance(m, ToolMessage) for m in stats["messages"]))
        self.assertEqual(contents[-1], "main-reply")     # 恢复后的回复已落库

    def test_pool_lazy_load_and_rebuild(self) -> None:
        """线程池懒加载：导入期无池实例；shutdown 后置 None，下次按需重建。"""
        agent = self.fx.agent
        self.assertIsNone(agent._COMPRESSION_POOL)  # 导入期零池实例
        pool1 = agent._get_compression_pool()
        self.assertIs(agent._get_compression_pool(), pool1)  # 同一实例复用
        agent.shutdown_compression_pool(wait=True, timeout=5)
        self.assertIsNone(agent._COMPRESSION_POOL)
        pool2 = agent._get_compression_pool()
        self.assertIsNot(pool2, pool1)  # 关闭后可重建
        pool2.shutdown(wait=True)  # 清理，避免残留线程干扰其他用例


class TestSyncFallback(unittest.TestCase):
    """熔断与开关回退。"""

    def test_hard_limit_sync_fallback(self) -> None:
        self.fx = _AgentFixture({"COMPRESS_ASYNC_ENABLED": "true", "COMPRESS_HARD_SYNC_CHARS": "30000"})
        try:
            agent = self.fx.agent
            self.fx.summary_llm._delay = 0.5
            # 种入超 30000 字的历史（6 轮 × 每轮约 8k 字符）
            self.fx.seed_history("t1", 6, pair_chars=4000)
            config = self.fx.config("t1")

            t0 = time.perf_counter()
            agent.chat_turn("tester", "t1", "触发硬上限熔断")
            elapsed = time.perf_counter() - t0

            # 熔断：压缩同步发生在图内，前台必须等摘要完成
            self.assertGreaterEqual(elapsed, 0.4)
            snap = agent.app.get_state(config)
            self.assertEqual(snap.values.get("summary"), "这是滚动摘要。")
            self.assertEqual(tuple(snap.next), ())
            # 压缩后历史回落到硬上限以内
            from core.compression import history_chars as hc
            self.assertLess(hc(snap.values["messages"]), 30000)
        finally:
            self.fx.close()

    def test_async_disabled_falls_back_to_in_graph_sync(self) -> None:
        self.fx = _AgentFixture({"COMPRESS_ASYNC_ENABLED": "false"})
        try:
            agent = self.fx.agent
            self.fx.summary_llm._delay = 0.3
            self.fx.seed_history("t1", 6)
            config = self.fx.config("t1")

            agent.chat_turn("tester", "t1", "同步模式一轮")
            snap = agent.app.get_state(config)
            # 同步模式下压缩在图内完成：回合返回即已有摘要
            self.assertEqual(snap.values.get("summary"), "这是滚动摘要。")
            self.assertEqual(tuple(snap.next), ())
        finally:
            self.fx.close()

    def test_hard_chars_floor_not_below_trigger(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        try:
            cfg, _ = _load_isolated_modules({"COMPRESS_HARD_SYNC_CHARS": "5"}, self.tmp.name)
            self.assertEqual(cfg.COMPRESS_HARD_SYNC_CHARS, cfg.COMPRESS_TRIGGER_CHARS)
            self.assertEqual(cfg.COMPRESS_ASYNC_ENABLED, True)
        finally:
            _close_agent_resources(sys.modules.get("agent"))
            self.tmp.cleanup()

    def test_hard_chars_negative_clamps_to_trigger(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        try:
            cfg, _ = _load_isolated_modules({"COMPRESS_HARD_SYNC_CHARS": "-100"}, self.tmp.name)
            self.assertEqual(cfg.COMPRESS_HARD_SYNC_CHARS, 12000)
            self.assertEqual(cfg.COMPRESS_HARD_SYNC_CHARS, cfg.COMPRESS_TRIGGER_CHARS)
        finally:
            _close_agent_resources(sys.modules.get("agent"))
            self.tmp.cleanup()

    def test_hard_chars_empty_string_uses_default(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        try:
            cfg, _ = _load_isolated_modules({"COMPRESS_HARD_SYNC_CHARS": ""}, self.tmp.name)
            self.assertEqual(cfg.COMPRESS_HARD_SYNC_CHARS, 30000)
        finally:
            _close_agent_resources(sys.modules.get("agent"))
            self.tmp.cleanup()


if __name__ == "__main__":
    unittest.main()

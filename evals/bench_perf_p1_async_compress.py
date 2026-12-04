"""
【方案B 基准：上下文压缩异步后置 当轮延迟对比 evals/bench_perf_p1_async_compress.py】
在无外部依赖(不调用真实 LLM)的确定性环境中，量化对比历史超出 COMPRESS_TRIGGER_CHARS(12000) 阈值当轮：
- 同步压缩模式（COMPRESS_ASYNC_ENABLED=false）：压缩在图内阻塞当轮
- 异步后置模式（COMPRESS_ASYNC_ENABLED=true）：压缩后台执行，当轮零阻塞

指标：
1. chat_turn 端到端耗时（同步 vs 异步）
2. 流式首个事件到达时间 TTFT-proxy（同步 vs 异步，工具审批事件）
3. 异步模式后台摘要耗时与回合+后台总完成时间
4. 压缩正确性核对：summary 落库、旧前缀摘除、尾消息完整、state.next == ()

运行方式：
    python evals/bench_perf_p1_async_compress.py
"""

import importlib
import json
import logging
import os
import sys
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from langchain_core.messages import AIMessage, HumanMessage  # noqa: E402


class _FakeLLM:
    def __init__(self, reply: str, delay: float):
        self._reply = reply
        self._delay = delay
        self.calls = 0
        self._lock = threading.Lock()

    def invoke(self, messages, *args, **kwargs):
        with self._lock:
            self.calls += 1
        time.sleep(self._delay)
        return AIMessage(content=self._reply, id=f"fake-{self.calls}")


def _close_agent_resources(agent_mod) -> None:
    root_logger = logging.getLogger()
    for h in list(root_logger.handlers):
        if isinstance(h, logging.FileHandler):
            root_logger.removeHandler(h)
            try:
                h.close()
            except Exception:
                pass


def load_agent(tmp_root: str):
    if "agent" in sys.modules:
        try:
            sys.modules["agent"]._CHECKPOINT_CONN.close()
        except Exception:
            pass
    env = {
        "LLM_API_KEY": "sk-bench",
        "LLM_BASE_URL": "https://api.example.com/v1",
        "LLM_MODEL": "bench-model",
        "EMBED_PROVIDER": "local",
        "RERANK_PROVIDER": "none",
        "TABULAR_ENABLED": "false",
        "STORAGE_DIR": tmp_root,
        "ENV_FILE": str(Path(tmp_root) / "nonexistent.env"),
        "WORKSPACE_CONFIG": "",
        "COMPRESS_ASYNC_ENABLED": "true",
        "COMPRESS_HARD_SYNC_CHARS": "30000",
    }
    saved = {}
    for k, v in env.items():
        saved[k] = os.environ.get(k)
        os.environ[k] = v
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


def seed_history(agent, thread_id: str, rounds: int) -> list:
    seeds = []
    for i in range(rounds):
        filler = f"历史内容{i}。" * 500
        seeds.append(HumanMessage(content=f"【第{i}轮】{filler}", id=f"bh-{i}"))
        seeds.append(AIMessage(content=f"【回复{i}】{filler}", id=f"ba-{i}"))
    seeds.append(("user", "seed-question"))
    seeds.append(AIMessage(content="seed-reply", id="ba-seed"))
    agent.app.update_state(
        {"configurable": {"thread_id": thread_id}},
        values={"messages": seeds, "user_id": "bench", "crag_retries": 0, "crag_note": ""},
        as_node="model",
    )
    return seeds


def measure_chat_turn(agent, thread_id: str) -> float:
    t0 = time.perf_counter()
    agent.chat_turn("bench", thread_id, "本轮请直接回答，无需查库")
    return (time.perf_counter() - t0) * 1000


def measure_stream_turn(agent, thread_id: str) -> dict:
    """正常完整消费一次流式问答：首个 token 计 TTFT，循环自然跑完计总耗时。
    流结束会自动投递后台压缩（不 break、不伪造 resume）。"""
    t0 = time.perf_counter()
    ttft_ms = None
    token_events = 0
    for event in agent.chat_turn_stream("bench", thread_id, "本轮请流式直接回答，无需查库"):
        if event.get("type") == "token":
            token_events += 1
            if ttft_ms is None:
                ttft_ms = (time.perf_counter() - t0) * 1000
    total_ms = (time.perf_counter() - t0) * 1000
    return {
        "ttft_ms": ttft_ms if ttft_ms is not None else -1.0,
        "stream_total_ms": total_ms,
        "token_events": token_events,
    }


def main():
    tmp = tempfile.TemporaryDirectory()
    cfg, agent = load_agent(tmp.name)
    config = lambda tid: {"configurable": {"thread_id": tid}}

    main_sync = _FakeLLM("main-reply", 0.02)
    main_async = _FakeLLM("main-reply", 0.02)
    summary_lsync = _FakeLLM("这是异步前的滚动摘要。", 0.6)
    summary_lasync = _FakeLLM("这是异步后的滚动摘要。", 0.6)

    report = {
        "bench": "bench_perf_p1_async_compress",
        "time": datetime.now().isoformat(timespec="seconds"),
        "langgraph_fast_llm_delay_ms": 600,
        "history_seed_chars": None,
        "trigger_chars": cfg.COMPRESS_TRIGGER_CHARS,
        "sync": {},
        "async": {},
    }

    from core.compression import history_chars

    # ---------- 模式一：同步压缩（原图内行为） ----------
    agent.COMPRESS_ASYNC_ENABLED = False
    seed_history(agent, "b-sync", 4)
    report["history_seed_chars"] = history_chars(
        agent.app.get_state(config("b-sync")).values["messages"]
    )
    with patch.object(agent, "llm_core", main_sync), \
         patch.object(agent, "llm_web", main_sync), \
         patch.object(agent, "fast_llm", summary_lsync):
        t0 = time.perf_counter()
        agent.chat_turn("bench", "b-sync", "本轮请直接回答，无需查库")
        report["sync"]["chat_turn_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        # 流式基准：完整消费流。同步模式下流结束时本就不投递后台压缩（原图内行为）
        seed_history(agent, "b-sync-s", 4)
        stream_sync = measure_stream_turn(agent, "b-sync-s")
        report["sync"]["stream_ttft_ms"] = round(stream_sync["ttft_ms"], 2)
        report["sync"]["stream_total_ms"] = round(stream_sync["stream_total_ms"], 2)
        report["sync"]["stream_token_events"] = stream_sync["token_events"]

    # ---------- 模式二：异步后置 ----------
    agent.COMPRESS_ASYNC_ENABLED = True
    seed_history(agent, "b-async", 4)
    with patch.object(agent, "llm_core", main_async), \
         patch.object(agent, "llm_web", main_async), \
         patch.object(agent, "fast_llm", summary_lasync):
        t0 = time.perf_counter()
        agent.chat_turn("bench", "b-async", "本轮请直接回答，无需查库")
        report["async"]["chat_turn_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        t_submit = time.perf_counter()

        drained = agent.wait_for_compressions(timeout=60)
        bg_ms = (time.perf_counter() - t_submit) * 1000
        report["async"]["background_summary_ms"] = round(bg_ms, 2)
        report["async"]["total_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        report["async"]["drained"] = bool(drained)

        seed_history(agent, "b-async-s", 4)
        stream_async = measure_stream_turn(agent, "b-async-s")
        report["async"]["stream_ttft_ms"] = round(stream_async["ttft_ms"], 2)
        report["async"]["stream_total_ms"] = round(stream_async["stream_total_ms"], 2)
        report["async"]["stream_token_events"] = stream_async["token_events"]
        agent.wait_for_compressions(timeout=60)

    # ---------- 正确性核对 ----------
    for mode, tids in (("sync", ("b-sync", "b-sync-s")), ("async", ("b-async", "b-async-s"))):
        report[mode]["verify"] = {}
        for tid in tids:
            snap = agent.app.get_state(config(tid))
            report[mode]["verify"][tid] = {
                "summary_set": bool(snap.values.get("summary")),
                "next_empty": not bool(snap.next),
                "msg_count": len(snap.values["messages"]),
                "summary_head": str(snap.values.get("summary", ""))[:12],
            }

    report["improvement"] = {
        "chat_turn_saved_pct": round(
            (1 - report["async"]["chat_turn_ms"] / report["sync"]["chat_turn_ms"]) * 100, 2
        ),
        "ttft_saved_pct": round(
            (1 - report["async"]["stream_ttft_ms"] / report["sync"]["stream_ttft_ms"]) * 100, 2
        )
        if report["sync"]["stream_ttft_ms"] > 0 and report["async"]["stream_ttft_ms"] > 0
        else None,
    }

    agent.wait_for_compressions(timeout=30)
    agent.shutdown_compression_pool(wait=True, timeout=30.0)
    agent._CHECKPOINT_CONN.close()
    _close_agent_resources(agent)
    tmp.cleanup()

    out_dir = PROJECT_DIR / "evals" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "bench_perf_p1_async_compress_latest.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=" * 64)
    print("TestAgent P1 上下文压缩异步后置 当轮延迟对比基准")
    print("=" * 64)
    print(f"[输入] 种子历史字符数: {report['history_seed_chars']} | 同步触发阈值: {report['trigger_chars']}")
    print(f"[模式] fast_llm 摘要延迟: {report['langgraph_fast_llm_delay_ms']}ms (模拟) | 主模型延迟 20ms")
    print("-" * 64)
    print(f"chat_turn 端到端   : 同步 {report['sync']['chat_turn_ms']}ms -> 异步 {report['async']['chat_turn_ms']}ms"
          f"（-{report['improvement']['chat_turn_saved_pct']}%）")
    print(f"流式首事件 TTFT    : 同步 {report['sync']['stream_ttft_ms']}ms -> 异步 {report['async']['stream_ttft_ms']}ms"
          f"（-{report['improvement']['ttft_saved_pct']}%）" if report["improvement"]["ttft_saved_pct"] is not None else "")
    print(f"异步后台摘要耗时   : {report['async']['background_summary_ms']}ms | 回合+后台合计 {report['async']['total_ms']}ms")
    print("-" * 64)
    print("正确性核对:")
    for mode in ("sync", "async"):
        for tid, v in report[mode]["verify"].items():
            print(f"  {mode:5s}/{tid}: summary={v['summary_head']}... | next=({'()' if v['next_empty'] else '非空'}) | messages={v['msg_count']}")
    print(f"\n基准结果已保存至：{out_path}")


if __name__ == "__main__":
    main()

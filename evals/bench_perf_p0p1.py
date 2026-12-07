"""
【P0+P1 在线性能优化实测基准脚本 evals/bench_perf_p0p1.py】
包含两部分实测：
1. 离线可复现压测（本地回环 HTTP/1.1 Keep-Alive Server，20 次请求）：
   - 对比 短连接（每次新建 httpx.Client）vs 连接池复用（core.http_client.get_http_client）
   - 统计 P50 / P95 / Mean / Total 耗时与真实 TCP accept() 建连次数及连接复用率
2. 真实 API 端到端实测（当 .env 中配置了有效 API Key 时自动执行，否则明确提示跳过）：
   - API 连接池复用 vs 短连接（真实 HTTPS/TLS /embeddings 往返对比）
   - Prompt Cache 分层命中对比（单条系统提示词 + CRAG 反馈挂载当前轮 ToolMessage vs 旧式前置动态注入，记录 cached_tokens / input_tokens / TTFT / 总耗时）
   - 快慢模型分流在摘要压缩与 CRAG 改写上的耗时对比

用法：
    python evals/bench_perf_p0p1.py --env-file .env
    python evals/bench_perf_p0p1.py --offline-only
"""

import argparse
import json
import os
import statistics
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx

EVALS_DIR = Path(__file__).resolve().parent
PROJECT_DIR = EVALS_DIR.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * pct))))
    return ordered[idx]


def _summarize(latencies_ms: list[float]) -> dict:
    return {
        "count": len(latencies_ms),
        "p50_ms": round(_percentile(latencies_ms, 0.50), 3),
        "p95_ms": round(_percentile(latencies_ms, 0.95), 3),
        "mean_ms": round(statistics.mean(latencies_ms), 3) if latencies_ms else 0.0,
        "total_ms": round(sum(latencies_ms), 3),
    }


class _CountingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True

    def __init__(self, server_address, RequestHandlerClass):
        self.accepted_connections = 0
        super().__init__(server_address, RequestHandlerClass)

    def get_request(self):
        conn, addr = super().get_request()
        self.accepted_connections += 1
        return conn, addr


class _MockApiHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format, *args):  # noqa: A002
        return

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        _ = self.rfile.read(length)
        if self.path.endswith("/embeddings"):
            body = json.dumps({"data": [{"index": 0, "embedding": [0.1, 0.2, 0.3]}]}).encode("utf-8")
        else:
            body = json.dumps({"results": [{"index": 0, "relevance_score": 0.95}]}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        self.wfile.write(body)


def bench_loopback_http_pool(n_requests: int = 20) -> dict:
    """本地回环 HTTP/1.1 Keep-Alive Server 20 次请求对比短连接与连接池复用。"""
    import config  # noqa: F401 - 确保先执行 _sanitize_socks_proxy_env()
    from core.http_client import get_http_client, reset_http_clients

    saved_no_proxy = os.environ.get("NO_PROXY")
    saved_no_proxy_lower = os.environ.get("no_proxy")
    os.environ["NO_PROXY"] = "127.0.0.1,localhost"
    os.environ["no_proxy"] = "127.0.0.1,localhost"

    server = _CountingHTTPServer(("127.0.0.1", 0), _MockApiHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{port}/v1/embeddings"
    payload = {"model": "bench-embed", "input": ["hello world"]}

    try:
        # 1) 基线：每次新建 httpx.Client
        server.accepted_connections = 0
        short_latencies: list[float] = []
        for _ in range(n_requests):
            t0 = time.perf_counter()
            with httpx.Client(timeout=30.0) as client:
                resp = client.post(url, json=payload)
                resp.raise_for_status()
            short_latencies.append((time.perf_counter() - t0) * 1000)
        short_conns = server.accepted_connections

        # 2) 优化：复用 core.http_client.get_http_client()
        reset_http_clients()
        server.accepted_connections = 0
        pool_latencies: list[float] = []
        pooled_client = get_http_client()
        for _ in range(n_requests):
            t0 = time.perf_counter()
            resp = pooled_client.post(url, json=payload)
            resp.raise_for_status()
            pool_latencies.append((time.perf_counter() - t0) * 1000)
        pool_conns = server.accepted_connections
        reset_http_clients()
    finally:
        server.shutdown()
        server.server_close()
        if saved_no_proxy is None:
            os.environ.pop("NO_PROXY", None)
        else:
            os.environ["NO_PROXY"] = saved_no_proxy
        if saved_no_proxy_lower is None:
            os.environ.pop("no_proxy", None)
        else:
            os.environ["no_proxy"] = saved_no_proxy_lower

    return {
        "n_requests": n_requests,
        "short_lived": {
            **_summarize(short_latencies),
            "tcp_connections": short_conns,
            "reuse_rate": round(max(0.0, 1.0 - short_conns / n_requests), 4),
        },
        "pooled": {
            **_summarize(pool_latencies),
            "tcp_connections": pool_conns,
            "reuse_rate": round(max(0.0, 1.0 - pool_conns / n_requests), 4),
        },
    }


def bench_live_api(n_http_calls: int = 8) -> dict:
    """在有效 API Key 可用时，实测真实 HTTPS 连接池、Prompt Cache 与快慢模型延迟。"""
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
    from langchain_openai import ChatOpenAI

    import agent
    from config import (
        EMBED_API_BASE,
        EMBED_API_KEY,
        EMBED_MODEL,
        EMBED_PROVIDER,
        FAST_LLM_API_KEY,
        FAST_LLM_BASE_URL,
        FAST_LLM_MODEL,
        LLM_API_KEY,
        LLM_BASE_URL,
        LLM_MODEL,
    )
    from core.http_client import get_http_client, reset_http_clients

    report: dict = {"available": True}

    # A. 真实 HTTPS /embeddings 连接池对比
    if EMBED_PROVIDER == "api" and (EMBED_API_BASE or LLM_BASE_URL) and (EMBED_API_KEY or LLM_API_KEY):
        api_base = (EMBED_API_BASE or LLM_BASE_URL).rstrip("/")
        api_key = EMBED_API_KEY or LLM_API_KEY
        url = api_base if api_base.endswith("/embeddings") else f"{api_base}/embeddings"
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        payload = {"model": EMBED_MODEL, "input": ["企业级 Agentic RAG 性能优化测试"]}

        short_ms: list[float] = []
        for _ in range(n_http_calls):
            t0 = time.perf_counter()
            with httpx.Client(timeout=30.0) as client:
                r = client.post(url, headers=headers, json=payload)
                r.raise_for_status()
            short_ms.append((time.perf_counter() - t0) * 1000)

        reset_http_clients()
        pool_ms: list[float] = []
        client = get_http_client()
        for _ in range(n_http_calls):
            t0 = time.perf_counter()
            r = client.post(url, headers=headers, json=payload)
            r.raise_for_status()
            pool_ms.append((time.perf_counter() - t0) * 1000)
        reset_http_clients()

        report["live_embed_http"] = {
            "endpoint": url,
            "short_lived": _summarize(short_ms),
            "pooled": _summarize(pool_ms),
        }

    # B. Prompt Cache 实测：统一走 agent.build_prompt_messages，对比分层方案与旧式动态前缀
    if LLM_API_KEY:
        bench_user = f"bench-cache-{os.getpid()}"
        summary_padding = "背景资料：" + ("遵守证据溯源、严禁编造数据与数值；" * 40)
        stable_history = [
            HumanMessage(content="请简要确认你已读取采购与安全规范。"),
            AIMessage(content="已确认，我将严格按文档出处与数值口径作答。"),
            HumanMessage(content="第一条规则：单笔采购超限额需要谁审批？请先记住这个上下文背景。"),
            AIMessage(content="明白，需要总工程师书面审批，我已记录该背景。"),
        ]
        current_question = HumanMessage(content="请用一句话回复：准备就绪。")

        def _build_prompt(history: list, crag_note: str = "") -> list:
            messages, _, _ = agent.build_prompt_messages(
                {
                    "user_id": bench_user,
                    "messages": history,
                    "summary": summary_padding,
                    "crag_note": crag_note,
                }
            )
            return messages

        def _measure_stream(llm_inst, messages: list) -> dict:
            t0 = time.perf_counter()
            ttft_ms = None
            last_in_tok = 0
            last_cached_tok = 0
            for chunk in llm_inst.stream(messages, stream_options={"include_usage": True}):
                if ttft_ms is None and getattr(chunk, "content", ""):
                    ttft_ms = (time.perf_counter() - t0) * 1000
                in_tok, cached_tok = agent._extract_cache_metrics(chunk)
                if in_tok > 0:
                    last_in_tok = in_tok
                    last_cached_tok = cached_tok
            total_ms = (time.perf_counter() - t0) * 1000
            return {
                "ttft_ms": round(ttft_ms or total_ms, 1),
                "total_ms": round(total_ms, 1),
                "input_tokens": last_in_tok,
                "cached_tokens": last_cached_tok,
                "cache_hit_ratio": round(last_cached_tok / last_in_tok, 4) if last_in_tok else 0.0,
            }

        stream_llm = ChatOpenAI(
            model=LLM_MODEL,
            base_url=LLM_BASE_URL,
            api_key=LLM_API_KEY,
            timeout=60.0,
            max_retries=1,
            max_tokens=128,
            stream_usage=True,
        )

        # Turn 1：冷预热前缀（单条 SystemMessage 由 build_prompt_messages 统一生成）
        turn1_msgs = _build_prompt([*stable_history, current_question])

        # Turn 2（优化后）：CRAG 反馈挂载到当前轮检索 ToolMessage，前缀保持稳定
        search_call = AIMessage(
            content="",
            tool_calls=[{"id": "tc-bench", "name": "search_knowledge_base", "args": {"query": "高处作业安全带"}}],
        )
        search_result = ToolMessage(
            content="检索结果：高处作业需佩戴五点式安全带。",
            tool_call_id="tc-bench",
            name="search_knowledge_base",
        )
        turn2_tail_msgs = _build_prompt(
            [*stable_history, current_question, search_call, search_result],
            crag_note="【CRAG 补充检索】高处作业需佩戴五点式安全带。",
        )

        # Turn 2（旧版对比）：动态 CRAG 反馈塞回 SystemMessage[0]，破坏整段前缀缓存
        turn2_old_msgs = list(turn1_msgs)
        turn2_old_msgs[0] = SystemMessage(
            content=(
                f"{turn1_msgs[0].content}\n\n<runtime_context>"
                f"<retrieval_feedback>旧式前置变动块：每次改写都变 {time.time()}</retrieval_feedback>"
                "</runtime_context>"
            )
        )

        try:
            prompt_cache_res = {
                "model": LLM_MODEL,
                "turn1_cold": _measure_stream(stream_llm, turn1_msgs),
                "turn2_layered_tail_feedback": _measure_stream(stream_llm, turn2_tail_msgs),
                "turn2_legacy_prefix_mutated": _measure_stream(stream_llm, turn2_old_msgs),
            }
        except Exception as exc:
            prompt_cache_res = {"model": LLM_MODEL, "error": f"{type(exc).__name__}: {exc}"}
        report["live_prompt_cache"] = prompt_cache_res

        # C. 快慢模型三条辅助链路实测：CRAG 改写 / 滚动摘要压缩 / 长期记忆冲突消解
        report["live_fast_slow_split"] = bench_fast_slow_split()

    return report


def _extract_usage(reply) -> tuple[int, int]:
    """
    从完整回复中提取输入/输出 token 数（无 usage 返回 (0, 0)）。
    兼容两种载体：
    - usage_metadata: {"input_tokens", "output_tokens"}（langchain 标准字段）
    - response_metadata["token_usage"]: {"prompt_tokens", "completion_tokens"}（OpenAI 原始回包）
    """
    usage = getattr(reply, "usage_metadata", None) or {}
    in_tok = usage.get("input_tokens", 0) or 0
    out_tok = usage.get("output_tokens", 0) or 0
    if not in_tok or not out_tok:
        resp_meta = getattr(reply, "response_metadata", None) or {}
        token_usage = resp_meta.get("token_usage") or {}
        in_tok = in_tok or token_usage.get("prompt_tokens", 0) or 0
        out_tok = out_tok or token_usage.get("completion_tokens", 0) or 0
    return int(in_tok), int(out_tok)


# 公开单价参考表（元 / 每百万 token）：(输入, 输出)。未收录模型则不计成本，仅统计 token。
# 价格仅为参考值（2026 年公开页面），以各平台当期实际价格为准；免费模型价格记 (0.0, 0.0)
MODEL_PRICES: dict[str, tuple[float, float]] = {
    "deepseek-chat": (2.0, 8.0),
    "deepseek-v3": (2.0, 8.0),
    "deepseek-v4": (2.0, 8.0),
    "deepseek-ai/deepseek-v4.1-flash": (1.0, 4.0),
    "deepseek-r1": (4.0, 16.0),
    "deepseek-reasoner": (4.0, 16.0),
    "Qwen/Qwen2.5-7B-Instruct": (0.35, 0.35),
    "Qwen/Qwen2.5-72B-Instruct": (4.0, 4.0),
    "Qwen/Qwen3-8B": (0.5, 2.0),
    "Qwen/Qwen3-32B": (2.0, 8.0),
    "THUDM/glm-4-9b-chat": (0.5, 0.5),
    "THUDM/GLM-4-32B": (2.0, 8.0),
    "Pro/Qwen/Qwen2.5-7B-Instruct": (0.0, 0.0),
    "Qwen/Qwen2.5-7B-Instruct (free)": (0.0, 0.0),
}


def _model_unit_price(model: str) -> tuple[float, float] | None:
    if not model:
        return None
    m = model.lower()
    for key, price in sorted(MODEL_PRICES.items(), key=lambda kv: len(kv[0]), reverse=True):
        if key.lower() in m:
            return price
    return None


def bench_fast_slow_split() -> dict:
    """
    对三条辅助链路分别用 base_llm / fast_llm 实测延迟、Token 与质量断言：
    1. CRAG 改写（3 组口语查询）：非空且关键词数 2~6；
    2. 滚动摘要压缩（1 组长多轮对话）：保留关键金额/审批角色/未结事项且不超过硬上限；
    3. 长期记忆冲突消解（NONE / UPDATE / DELETE / ADD 4 类样本）：输出合法 JSON 且动作正确。
    """
    from langchain_core.messages import HumanMessage, SystemMessage

    import agent
    from config import FAST_LLM_BASE_URL, FAST_LLM_MODEL, LLM_MODEL, SUMMARY_HARD_CAP
    from core.compression import summarize_with_llm
    from core.storage.chroma_memory import CONFLICT_JUDGE_PROMPT, _parse_judge_json

    report: dict = {
        "base_model": LLM_MODEL,
        "fast_model": FAST_LLM_MODEL,
        "reused_same_instance": agent.fast_llm is agent.base_llm,
        "fast_base_url": FAST_LLM_BASE_URL,
    }

    base_price = _model_unit_price(LLM_MODEL)
    fast_price = _model_unit_price(FAST_LLM_MODEL)
    report["unit_prices_per_m_tokens"] = {"base": base_price, "fast": fast_price}

    def _measure(llm_inst, prompts: list, outputs_from_messages: bool = True) -> dict:
        latencies: list[float] = []
        in_toks: list[int] = []
        out_toks: list[int] = []
        outputs: list[str] = []
        for msgs in prompts:
            t0 = time.perf_counter()
            reply = llm_inst.invoke(msgs)
            latencies.append((time.perf_counter() - t0) * 1000)
            it, ot = _extract_usage(reply)
            in_toks.append(it)
            out_toks.append(ot)
            outputs.append(str(getattr(reply, "content", "")))
        return {
            "count": len(prompts),
            "p50_ms": round(_percentile(latencies, 0.5), 1),
            "mean_ms": round(statistics.mean(latencies), 1) if latencies else 0.0,
            "input_tokens": int(statistics.mean(in_toks)) if in_toks else 0,
            "output_tokens": int(statistics.mean(out_toks)) if out_toks else 0,
            "total_input_tokens": int(sum(in_toks)),
            "total_output_tokens": int(sum(out_toks)),
            "outputs": outputs,
        }

    # ---------- 1. CRAG 改写 ----------
    rewrite_prompts = [
        "用户提问：那上个月采购的那个激光测量仪器大概多少钱来着？\n"
        "刚才的知识库检索精排得分偏低。请提取或改写为 2~4 个更精准的关键词（只输出关键词，空格隔开）：",
        "用户提问：公司那个出差报销的单子要找谁签字啊？\n"
        "刚才的知识库检索精排得分偏低。请提取或改写为 2~4 个更精准的关键词（只输出关键词，空隔开）：",
        "用户提问：去年的年报里那个研发投入占比是多少的？\n"
        "刚才的知识库检索精排得分偏低。请提取或改写为 2~4 个更精准的关键词（只输出关键词，空格隔开）：",
    ]
    base_rewrite = _measure(agent.base_llm, [[HumanMessage(content=p)] for p in rewrite_prompts])
    fast_rewrite = _measure(agent.fast_llm, [[HumanMessage(content=p)] for p in rewrite_prompts])

    def _rewrite_quality(outputs: list[str]) -> dict:
        checks = []
        for out in outputs:
            words = out.replace("、", " ").replace(",", " ").split()
            checks.append(bool(out.strip()) and 2 <= len(words) <= 6)
        return {"n_pass": sum(checks), "total": len(checks), "passed": all(checks)}

    # ---------- 2. 滚动摘要压缩 ----------
    from langchain_core.messages import AIMessage

    long_history = []
    for i, turn in enumerate([
        "请记录：本项目本年度采购预算总额为50000元，全部设备采购需要总工程师书面审批。",
        "好的，我已记录。请问还有什么需要注意的吗？",
        "补充一下：设备验收流程目前是未结事项，预计下季度完成。",
        "收到。验收完成后需要同步更新台账吗？",
        "另外，上次会议决定供应商准入标准提高到三年以上。",
        "明白，供应商准入按三年以上执行。",
        "再记一条：仓库盘点固定在每月最后一个工作日进行。",
        "已记录每月末盘点安排。",
        "还有，耗材领用需要部门负责人与库管员双人签字。",
        "好的，耗材领用双人签字规则已记录。",
    ]):
        long_history.append(HumanMessage(content=turn) if i % 2 == 0 else AIMessage(content=turn))

    def _summary_quality(summary: str) -> dict:
        return {
            "keeps_amount_50000": "50000" in summary,
            "keeps_role_chief_engineer": "总工程师" in summary,
            "keeps_pending_item": "未结" in summary,
            "within_hard_cap": len(summary) <= SUMMARY_HARD_CAP,
        }

    try:
        t0 = time.perf_counter()
        base_summary = summarize_with_llm(agent.base_llm, long_history)
        base_summary_ms = round((time.perf_counter() - t0) * 1000, 1)
        t0 = time.perf_counter()
        fast_summary = summarize_with_llm(agent.fast_llm, long_history)
        fast_summary_ms = round((time.perf_counter() - t0) * 1000, 1)
        summary_part = {
            "base": {"latency_ms": base_summary_ms, "summary_len": len(base_summary),
                     "quality": _summary_quality(base_summary)},
            "fast": {"latency_ms": fast_summary_ms, "summary_len": len(fast_summary),
                     "quality": _summary_quality(fast_summary)},
        }
    except Exception as exc:
        summary_part = {"error": f"{type(exc).__name__}: {exc}"}

    # ---------- 3. 长期记忆冲突消解 ----------
    conflict_cases = [
        ("NONE", "m1", "用户喜欢喝冰美式", "我平时最爱的就是冰美式"),
        ("UPDATE", "m2", "用户居住在上海", "我最近搬到北京居住了"),
        ("DELETE", "m3", "用户每天喝咖啡", "我已经不喝咖啡了"),
        ("ADD", "m4", "用户喜欢冰美式", "我对牛奶过敏"),
    ]
    conflict_prompts = []
    for _action, mid, old, new in conflict_cases:
        conflict_prompts.append(
            f"<existing_memories>\n- id=\"{mid}\" | 内容：{old}\n</existing_memories>\n\n"
            f"<new_statement>\n{new}\n</new_statement>"
        )

    def _judge(llm_inst) -> dict:
        # 与生产 chroma_memory.remember_smart 完全对齐：SystemMessage(CONFLICT_JUDGE_PROMPT) + HumanMessage
        judge_msgs = [
            [SystemMessage(content=CONFLICT_JUDGE_PROMPT), HumanMessage(content=p)]
            for p in conflict_prompts
        ]
        res = _measure(llm_inst, judge_msgs)
        actions_ok = []
        actions: list[str] = []
        for out in res.pop("outputs", []):
            try:
                decision = _parse_judge_json(out)
                action = str(decision.get("action", "")).upper()
                if action == "NULL":
                    action = ""
            except Exception:
                action = ""
            actions.append(action)
        for pred, (expect, *_rest) in zip(actions, conflict_cases):
            actions_ok.append(pred == expect)
        res["actions"] = actions
        res["actions_correct"] = sum(actions_ok)
        res["total"] = len(conflict_cases)
        return res

    report["crag_rewrite"] = {
        "base": base_rewrite, "fast": fast_rewrite,
        "base_quality": _rewrite_quality(base_rewrite["outputs"]),
        "fast_quality": _rewrite_quality(fast_rewrite["outputs"]),
    }
    for key in ("base", "fast"):
        report["crag_rewrite"][key].pop("outputs", None)
    report["rolling_summary"] = summary_part
    try:
        report["memory_conflict"] = {
            "base": _judge(agent.base_llm),
            "fast": _judge(agent.fast_llm),
        }
    except Exception as exc:
        report["memory_conflict"] = {"error": f"{type(exc).__name__}: {exc}"}

    # ---------- 成本折算（三条链路真实 Token 汇总） ----------
    def _chain_total(section: dict, side: str, total_in: int, total_out: int) -> tuple[int, int]:
        s = section.get(side)
        if isinstance(s, dict) and "error" not in s:
            total_in += int(s.get("total_input_tokens", 0) or 0)
            total_out += int(s.get("total_output_tokens", 0) or 0)
        return total_in, total_out

    base_in, base_out = 0, 0
    fast_in, fast_out = 0, 0
    base_in, base_out = _chain_total(report["crag_rewrite"], "base", base_in, base_out)
    fast_in, fast_out = _chain_total(report["crag_rewrite"], "fast", fast_in, fast_out)
    if isinstance(report.get("memory_conflict"), dict) and "error" not in report["memory_conflict"]:
        base_in, base_out = _chain_total(report["memory_conflict"], "base", base_in, base_out)
        fast_in, fast_out = _chain_total(report["memory_conflict"], "fast", fast_in, fast_out)
    if isinstance(report.get("rolling_summary"), dict) and "error" not in report.get("rolling_summary", {}):
        # summarize_with_llm 不回传 usage；按输出长度保守补记输出 Token（中文约 1 字 ≈ 0.6 token）
        for side in ("base", "fast"):
            s = report["rolling_summary"].get(side)
            if isinstance(s, dict):
                est_out = int(s.get("summary_len", 0) * 0.6)
                if side == "base":
                    base_out += est_out
                else:
                    fast_out += est_out
                # 输入按整段对话长度估算
                hist_chars = sum(len(m.content) for m in long_history if isinstance(m.content, str))
                est_in = int(hist_chars * 0.6)
                if side == "base":
                    base_in += est_in
                else:
                    fast_in += est_in

    if base_price and fast_price:
        n_calls = len(rewrite_prompts) + len(conflict_cases) + 1  # 改写 + 记忆消解 + 摘要（单侧）
        base_cost_100r = (base_in / 1e6 * base_price[0] + base_out / 1e6 * base_price[1]) / max(1, n_calls) * 300
        fast_cost_100r = (fast_in / 1e6 * fast_price[0] + fast_out / 1e6 * fast_price[1]) / max(1, n_calls) * 300
        report["cost_estimate"] = {
            "note": ("三条辅助链路实测 Token 折算（摘要链路 Token 为字符长度保守估算）；"
                     "单价为公开参考价（元/百万 token），免费模型记 0；百轮口径 = 每轮 3 次辅助调用 × 100 轮"),
            "base_total_input_tokens": base_in,
            "base_total_output_tokens": base_out,
            "fast_total_input_tokens": fast_in,
            "fast_total_output_tokens": fast_out,
            "base_per_100_rounds_cny": round(base_cost_100r, 4),
            "fast_per_100_rounds_cny": round(fast_cost_100r, 4),
            "saving_ratio": (round(1 - fast_cost_100r / base_cost_100r, 4) if base_cost_100r > 0
                             else (0.0 if fast_cost_100r == 0 else None)),
        }
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="TestAgent P0+P1 在线性能优化基准测试")
    parser.add_argument("--env-file", default="", help="指定 .env 路径用于实测在线 API")
    parser.add_argument("--offline-only", action="store_true", help="仅跑本地回环离线压测")
    parser.add_argument("--fast-model", default="", help="覆盖 FAST_LLM_MODEL（A/B 对照时无需改 .env）")
    parser.add_argument("--fast-base-url", default="", help="覆盖 FAST_LLM_BASE_URL（默认沿用主模型网关）")
    parser.add_argument("--fast-api-key", default="", help="覆盖 FAST_LLM_API_KEY（同网关时默认沿用主 Key）")
    args = parser.parse_args()

    if args.env_file:
        os.environ["ENV_FILE"] = str(Path(args.env_file).expanduser().resolve())
    # 命令行覆盖必须在 config 首次导入前生效；未显式指定时由 config 回退逻辑自动沿用主模型网关/Key
    if args.fast_model:
        os.environ["FAST_LLM_MODEL"] = args.fast_model
    if args.fast_base_url:
        os.environ["FAST_LLM_BASE_URL"] = args.fast_base_url
    if args.fast_api_key:
        os.environ["FAST_LLM_API_KEY"] = args.fast_api_key

    print("=" * 68)
    print("TestAgent P0+P1 在线性能优化实测基准")
    print("=" * 68)

    loopback = bench_loopback_http_pool(20)
    print("\n[1] 本地回环 HTTP/1.1 Keep-Alive（20 次连续请求）")
    print(
        f"  短连接   : P50={loopback['short_lived']['p50_ms']}ms | P95={loopback['short_lived']['p95_ms']}ms | "
        f"Total={loopback['short_lived']['total_ms']}ms | TCP建连={loopback['short_lived']['tcp_connections']} | "
        f"复用率={loopback['short_lived']['reuse_rate']*100:.1f}%"
    )
    print(
        f"  连接池复用: P50={loopback['pooled']['p50_ms']}ms | P95={loopback['pooled']['p95_ms']}ms | "
        f"Total={loopback['pooled']['total_ms']}ms | TCP建连={loopback['pooled']['tcp_connections']} | "
        f"复用率={loopback['pooled']['reuse_rate']*100:.1f}%"
    )

    live_report: dict = {"available": False, "reason": "offline-only"}
    if not args.offline_only:
        from config import LLM_API_KEY

        if not LLM_API_KEY:
            live_report = {"available": False, "reason": "未检测到可用 LLM_API_KEY，跳过真实 API 实测"}
            print(f"\n[2] 真实 API 实测：已跳过（{live_report['reason']}）")
        else:
            live_report = bench_live_api()
            if "live_embed_http" in live_report:
                eh = live_report["live_embed_http"]
                print(f"\n[2A] 真实 HTTPS Embedding 连接池对比 ({eh['endpoint']})")
                print(
                    f"  短连接   : P50={eh['short_lived']['p50_ms']}ms | P95={eh['short_lived']['p95_ms']}ms | "
                    f"Mean={eh['short_lived']['mean_ms']}ms"
                )
                print(
                    f"  连接池复用: P50={eh['pooled']['p50_ms']}ms | P95={eh['pooled']['p95_ms']}ms | "
                    f"Mean={eh['pooled']['mean_ms']}ms"
                )
            if "live_prompt_cache" in live_report:
                pc = live_report["live_prompt_cache"]
                print(f"\n[2B] 真实 Prompt Cache 命中对比 ({pc['model']})")
                if "error" in pc:
                    print(f"  实测异常: {pc['error']}")
                else:
                    for label in ("turn1_cold", "turn2_layered_tail_feedback", "turn2_legacy_prefix_mutated"):
                        m = pc[label]
                        print(
                            f"  {label:<28}: input={m['input_tokens']} | cached={m['cached_tokens']} "
                            f"({m['cache_hit_ratio']*100:.1f}%) | TTFT={m['ttft_ms']}ms | total={m['total_ms']}ms"
                        )
            if "live_fast_slow_split" in live_report:
                fs = live_report["live_fast_slow_split"]
                print("\n[2C] 快慢模型三条辅助链路对比")
                print(
                    f"  base={fs['base_model']} | fast={fs['fast_model']} | "
                    f"reused_same={fs['reused_same_instance']}"
                )
                if "crag_rewrite" in fs:
                    cr = fs["crag_rewrite"]
                    print(
                        f"  CRAG改写  : base P50={cr['base']['p50_ms']}ms | fast P50={cr['fast']['p50_ms']}ms | "
                        f"质量 base {cr['base_quality']['n_pass']}/{cr['base_quality']['total']} | "
                        f"fast {cr['fast_quality']['n_pass']}/{cr['fast_quality']['total']}"
                    )
                if "rolling_summary" in fs and "error" not in fs["rolling_summary"]:
                    rs = fs["rolling_summary"]
                    bq, fq = rs["base"]["quality"], rs["fast"]["quality"]
                    print(
                        f"  摘要压缩  : base {rs['base']['latency_ms']}ms | fast {rs['fast']['latency_ms']}ms | "
                        f"质量(金额/角色/未结/上限) base={sum(bq.values())}/4 fast={sum(fq.values())}/4"
                    )
                if "memory_conflict" in fs and "error" not in fs["memory_conflict"]:
                    mc = fs["memory_conflict"]
                    print(
                        f"  记忆消解  : base 动作正确 {mc['base']['actions_correct']}/{mc['base']['total']} "
                        f"P50={mc['base']['p50_ms']}ms | fast 动作正确 {mc['fast']['actions_correct']}/{mc['fast']['total']} "
                        f"P50={mc['fast']['p50_ms']}ms"
                    )
                if fs.get("cost_estimate"):
                    ce = fs["cost_estimate"]
                    if ce.get("saving_ratio") is not None:
                        print(
                            f"  成本折算  : 降幅 {ce['saving_ratio']:.1%} | 百轮折算 base {ce['base_per_100_rounds_cny']}元 vs fast {ce['fast_per_100_rounds_cny']}元"
                        )

    out_dir = EVALS_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "bench_perf_p0p1_latest.json"
    out_path.write_text(
        json.dumps({"loopback_http": loopback, "live_api": live_report}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n基准结果已保存至：{out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

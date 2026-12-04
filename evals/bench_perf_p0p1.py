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

        # C. 快慢模型在 CRAG 改写与摘要上的耗时对比
        rewrite_msg = [
            HumanMessage(
                content="用户提问：那上个月采购的那个激光仪多少钱来着？\n"
                "刚才的知识库检索精排得分偏低。请提取或改写为 2~4 个更精准的关键词（只输出关键词，空格隔开）："
            )
        ]
        try:
            t0 = time.perf_counter()
            _ = agent.base_llm.invoke(rewrite_msg)
            base_rewrite_ms = round((time.perf_counter() - t0) * 1000, 1)

            t0 = time.perf_counter()
            _ = agent.fast_llm.invoke(rewrite_msg)
            fast_rewrite_ms = round((time.perf_counter() - t0) * 1000, 1)

            report["live_fast_slow_split"] = {
                "base_model": LLM_MODEL,
                "fast_model": FAST_LLM_MODEL,
                "reused_same_instance": agent.fast_llm is agent.base_llm,
                "base_rewrite_ms": base_rewrite_ms,
                "fast_rewrite_ms": fast_rewrite_ms,
                "fast_base_url": FAST_LLM_BASE_URL,
                "has_separate_fast_key": bool(FAST_LLM_API_KEY and FAST_LLM_API_KEY != LLM_API_KEY),
            }
        except Exception as exc:
            report["live_fast_slow_split"] = {
                "base_model": LLM_MODEL,
                "fast_model": FAST_LLM_MODEL,
                "error": f"{type(exc).__name__}: {exc}",
            }

    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="TestAgent P0+P1 在线性能优化基准测试")
    parser.add_argument("--env-file", default="", help="指定 .env 路径用于实测在线 API")
    parser.add_argument("--offline-only", action="store_true", help="仅跑本地回环离线压测")
    args = parser.parse_args()

    if args.env_file:
        os.environ["ENV_FILE"] = str(Path(args.env_file).expanduser().resolve())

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
                print("\n[2C] 快慢模型分流对比")
                if "error" in fs:
                    print(f"  实测异常: {fs['error']}")
                else:
                    print(
                        f"  base={fs['base_model']} ({fs['base_rewrite_ms']}ms) | "
                        f"fast={fs['fast_model']} ({fs['fast_rewrite_ms']}ms) | "
                        f"reused_same={fs['reused_same_instance']}"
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

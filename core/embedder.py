"""
【模块 2：向量计算模块 embedder.py】
支持双模式可插拔：
- EMBED_PROVIDER=local：懒加载本地 SentenceTransformer（仅 local 模式才导入 torch/sentence_transformers）
- EMBED_PROVIDER=api：调用标准 OpenAI 兼容 /embeddings 接口，零本地模型依赖
"""

import math
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from functools import lru_cache

import httpx

from config import (
    EMBED_API_BASE,
    EMBED_API_KEY,
    EMBED_BATCH_SIZE,
    EMBED_MAX_CONCURRENCY,
    EMBED_MAX_RETRIES,
    EMBED_MODEL,
    EMBED_PROVIDER,
    LLM_API_KEY,
    LLM_BASE_URL,
    MODEL_CACHE_DIR,
    QUERY_INSTRUCTION,
)
from core.http_client import get_http_client


# ==================== 【块 1】本地模型懒加载（按需导入 sentence_transformers） ====================
@lru_cache(maxsize=1)
def _get_local_model():
    """仅在 local 模式下才导入 SentenceTransformer，API 模式完全不触发 PyTorch 加载。"""
    from sentence_transformers import SentenceTransformer

    try:
        return SentenceTransformer(
            EMBED_MODEL,
            cache_folder=str(MODEL_CACHE_DIR),
            local_files_only=True,
        )
    except Exception:
        return SentenceTransformer(
            EMBED_MODEL,
            cache_folder=str(MODEL_CACHE_DIR),
        )


# ==================== 【块 2】OpenAI 兼容 /embeddings API 客户端 ====================
_MAX_RETRY_DELAY_SECONDS = 5.0


class _EmbedAborted(RuntimeError):
    """内部信号：并发 batch 已被其他失败中断，不再发送后续请求。"""


def _is_retryable_status(status_code) -> bool:
    if not isinstance(status_code, int):
        return False
    return status_code == 429 or 500 <= status_code < 600


def _retry_delay_seconds(resp, attempt: int) -> float:
    """优先尊重 Retry-After，否则按 0.5s / 1s / 2s 指数退避，并做上限保护。"""
    if resp is not None:
        retry_after = resp.headers.get("Retry-After", "").strip()
        if retry_after:
            try:
                seconds = float(retry_after)
            except ValueError:
                seconds = math.nan
            if math.isfinite(seconds):
                return min(max(seconds, 0.0), _MAX_RETRY_DELAY_SECONDS)
    return min(0.5 * (2 ** attempt), _MAX_RETRY_DELAY_SECONDS)


def _check_abort(abort_event: threading.Event | None) -> None:
    if abort_event is not None and abort_event.is_set():
        raise _EmbedAborted("Embedding 并发调用已中断。")


def _wait_or_abort(abort_event: threading.Event | None, seconds: float) -> None:
    """可被中断的退避等待；收到 abort 信号立即唤醒，避免拖慢失败返回。"""
    if abort_event is None:
        time.sleep(seconds)
        return
    if abort_event.wait(seconds):
        raise _EmbedAborted("Embedding 并发调用已中断。")


def _embed_batch(
    client,
    url: str,
    headers: dict,
    batch: list[str],
    abort_event: threading.Event | None = None,
) -> list[list[float]]:
    """发送单个 batch；429/5xx 与传输层瞬断自动重试，其余错误立即抛出。"""
    for attempt in range(EMBED_MAX_RETRIES + 1):
        _check_abort(abort_event)
        try:
            resp = client.post(
                url,
                headers=headers,
                json={"model": EMBED_MODEL, "input": batch},
            )
        except httpx.TransportError:
            if attempt >= EMBED_MAX_RETRIES:
                raise
            _wait_or_abort(abort_event, _retry_delay_seconds(None, attempt))
            continue

        if _is_retryable_status(resp.status_code) and attempt < EMBED_MAX_RETRIES:
            _wait_or_abort(abort_event, _retry_delay_seconds(resp, attempt))
            continue

        resp.raise_for_status()
        payload = resp.json()
        items = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(items, list) or len(items) != len(batch):
            actual = len(items) if isinstance(items, list) else "非列表"
            raise RuntimeError(f"Embedding API 返回条数异常：期望 {len(batch)}，实际 {actual}")
        try:
            ordered = sorted(items, key=lambda item: int(item["index"]))
            indices = [int(item["index"]) for item in ordered]
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError("Embedding API 返回缺少合法的 index 字段。") from exc
        if indices != list(range(len(batch))):
            raise RuntimeError(f"Embedding API 返回 index 不连续：{indices}")
        return [item["embedding"] for item in ordered]

    raise RuntimeError("Embedding API 重试次数已耗尽。")


def _embed_via_api(texts: list[str]) -> list[list[float]]:
    api_base = (EMBED_API_BASE or LLM_BASE_URL).rstrip("/")
    api_key = EMBED_API_KEY or LLM_API_KEY
    if not api_base:
        raise RuntimeError("EMBED_PROVIDER=api 时必须配置 EMBED_API_BASE（或 LLM_BASE_URL）。")
    if not api_key:
        raise RuntimeError("EMBED_PROVIDER=api 时必须配置 EMBED_API_KEY（或 LLM_API_KEY）。")

    url = api_base if api_base.endswith("/embeddings") else f"{api_base}/embeddings"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    client = get_http_client()

    batches = [
        texts[i : i + EMBED_BATCH_SIZE]
        for i in range(0, len(texts), EMBED_BATCH_SIZE)
    ]
    if not batches:
        return []
    if len(batches) == 1 or EMBED_MAX_CONCURRENCY <= 1:
        vectors: list[list[float]] = []
        for batch in batches:
            vectors.extend(_embed_batch(client, url, headers, batch))
        return vectors

    workers = min(EMBED_MAX_CONCURRENCY, len(batches))
    slots: list[list[list[float]] | None] = [None] * len(batches)
    abort_event = threading.Event()
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="embed") as executor:
        # 滚动窗口提交：在途任务数始终不超过并发上限；任一任务失败后不再提交新批次。
        pending = {}
        next_idx = 0
        try:
            while next_idx < len(batches) and len(pending) < workers:
                pending[executor.submit(_embed_batch, client, url, headers, batches[next_idx], abort_event)] = next_idx
                next_idx += 1
            while pending:
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    idx = pending.pop(future)
                    try:
                        slots[idx] = future.result()
                    except _EmbedAborted:
                        if abort_event.is_set():
                            continue
                        raise
                    if next_idx < len(batches):
                        pending[executor.submit(_embed_batch, client, url, headers, batches[next_idx], abort_event)] = next_idx
                        next_idx += 1
        except BaseException:
            abort_event.set()
            for future in pending:
                future.cancel()
            raise

    ordered_batches: list[list[list[float]]] = []
    for slot in slots:
        if slot is None:
            raise RuntimeError("Embedding 并发任务未全部完成。")
        ordered_batches.append(slot)
    return [vector for batch_vectors in ordered_batches for vector in batch_vectors]


# ==================== 【块 3】统一对外向量化接口 ====================
def embed_docs(texts: list[str]) -> list[list[float]]:
    """给一批文档块算向量。"""
    if not texts:
        return []
    if EMBED_PROVIDER == "local":
        vecs = _get_local_model().encode(
            texts,
            normalize_embeddings=True,
            batch_size=32,
            show_progress_bar=False,
        )
        return vecs.tolist()
    if EMBED_PROVIDER == "api":
        return _embed_via_api(texts)
    raise ValueError(f"不支持的 EMBED_PROVIDER：{EMBED_PROVIDER}（可选：local / api）")


def embed_query(question: str) -> list[float]:
    """给用户提问算向量；使用 BGE 系列模型时自动拼接官方检索指令。"""
    text = (
        f"{QUERY_INSTRUCTION}{question}"
        if QUERY_INSTRUCTION and "bge" in EMBED_MODEL.lower()
        else question
    )
    if EMBED_PROVIDER == "local":
        vec = _get_local_model().encode(
            text,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vec.tolist()
    if EMBED_PROVIDER == "api":
        return _embed_via_api([text])[0]
    raise ValueError(f"不支持的 EMBED_PROVIDER：{EMBED_PROVIDER}（可选：local / api）")

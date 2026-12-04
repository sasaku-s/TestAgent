"""
【模块 2.1：共享 HTTP 连接池管理 core/http_client.py】
为在线 Embedding / Rerank API 提供线程安全的懒加载持久化 httpx.Client 单例，
避免每次请求重复执行 TCP + TLS 握手。
"""

import atexit
import threading

import httpx

_DEFAULT_LIMITS = httpx.Limits(
    max_connections=20,
    max_keepalive_connections=10,
    keepalive_expiry=60.0,
)
_DEFAULT_TIMEOUT = httpx.Timeout(30.0, connect=10.0)

_CLIENT_LOCK = threading.Lock()
_client: httpx.Client | None = None


def get_http_client() -> httpx.Client:
    """返回线程安全的懒加载持久化 httpx.Client 单例；不在模块导入阶段创建连接。"""
    global _client
    client = _client
    if client is not None and not client.is_closed:
        return client

    with _CLIENT_LOCK:
        client = _client
        if client is None or client.is_closed:
            client = httpx.Client(limits=_DEFAULT_LIMITS, timeout=_DEFAULT_TIMEOUT)
            _client = client
        return client


def close_http_clients() -> None:
    """关闭共享 httpx.Client 单例并释放底层连接池。"""
    global _client
    with _CLIENT_LOCK:
        client = _client
        _client = None
    if client is not None and not client.is_closed:
        client.close()


def reset_http_clients() -> None:
    """重置共享客户端单例（供单元测试与压测脚本清理状态）。"""
    close_http_clients()


atexit.register(close_http_clients)

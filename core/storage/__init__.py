"""存储层工厂入口：根据 STORAGE_BACKEND 按需实例化对应后端。"""

from config import STORAGE_BACKEND
from core.storage.base import DocumentStore, MemoryStore
from core.storage.chroma_kb import ChromaDocumentStore
from core.storage.chroma_memory import ChromaMemoryStore

_DOC_STORE: DocumentStore | None = None
_MEM_STORE: MemoryStore | None = None


def get_document_store() -> DocumentStore:
    global _DOC_STORE
    if _DOC_STORE is None:
        if STORAGE_BACKEND == "chroma":
            _DOC_STORE = ChromaDocumentStore()
        else:
            raise ValueError(f"Unsupported STORAGE_BACKEND: {STORAGE_BACKEND}")
    return _DOC_STORE


def get_memory_store() -> MemoryStore:
    global _MEM_STORE
    if _MEM_STORE is None:
        if STORAGE_BACKEND == "chroma":
            _MEM_STORE = ChromaMemoryStore()
        else:
            raise ValueError(f"Unsupported STORAGE_BACKEND: {STORAGE_BACKEND}")
    return _MEM_STORE


def reset_stores() -> None:
    """重置进程内缓存的存储实例（主要用于测试切换配置）。"""
    global _DOC_STORE, _MEM_STORE
    _DOC_STORE = None
    _MEM_STORE = None


__all__ = [
    "DocumentStore",
    "MemoryStore",
    "get_document_store",
    "get_memory_store",
    "reset_stores",
]

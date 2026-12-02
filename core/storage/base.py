"""存储层抽象契约（Protocol）：让编排层与工具层彻底解耦于具体数据库后端。"""

from typing import Protocol, runtime_checkable

from config import KB_TOP_K, MEMORY_MAX_DISTANCE, MEMORY_TOP_K


@runtime_checkable
class DocumentStore(Protocol):
    """非结构化文档知识库存储契约。"""

    def sync(self) -> dict:
        """增量同步文档源到索引库，返回同步统计。"""
        ...

    def search(self, query: str, top_k: int = KB_TOP_K, use_rerank: bool = ...) -> list[dict]:
        """执行检索与精排，返回标准命中的文档块列表。"""
        ...

    def count(self) -> int:
        """返回当前索引库中的文档块总数。"""
        ...


@runtime_checkable
class MemoryStore(Protocol):
    """多租户长期记忆存储契约。"""

    def remember(self, user_id: str, content: str, kind: str = "fact") -> str:
        """写入或幂等覆盖一条长期记忆。"""
        ...

    def recall(
        self,
        user_id: str,
        query: str,
        k: int = MEMORY_TOP_K,
        max_distance: float = MEMORY_MAX_DISTANCE,
    ) -> list[dict]:
        """按语义召回指定用户的长期记忆。"""
        ...

    def delete(self, user_id: str, mem_id: str) -> bool:
        """安全删除指定用户的单条记忆。"""
        ...

    def forget_all(self, user_id: str) -> int:
        """清空指定用户的全部长期记忆，返回删除条数。"""
        ...

    def remember_smart(self, user_id: str, content: str, kind: str = "fact", llm=None) -> str:
        """带语义冲突消解的记忆写入。"""
        ...

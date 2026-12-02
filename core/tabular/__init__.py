"""结构化表格与外部只读数据库包入口。"""

from core.tabular.db_manager import DataQueryManager
from core.tabular.duckdb_store import DuckDBTableStore

_TABLE_STORE: DuckDBTableStore | None = None
_DATA_MANAGER: DataQueryManager | None = None


def get_table_store() -> DuckDBTableStore:
    global _TABLE_STORE
    if _TABLE_STORE is None:
        _TABLE_STORE = DuckDBTableStore()
    return _TABLE_STORE


def get_data_manager() -> DataQueryManager:
    global _DATA_MANAGER
    if _DATA_MANAGER is None:
        _DATA_MANAGER = DataQueryManager(table_store=get_table_store())
    return _DATA_MANAGER


def reset_tabular() -> None:
    """重置进程内缓存的结构化存储实例（主要用于测试切换配置）。"""
    global _TABLE_STORE, _DATA_MANAGER
    _TABLE_STORE = None
    _DATA_MANAGER = None


__all__ = [
    "DuckDBTableStore",
    "DataQueryManager",
    "get_table_store",
    "get_data_manager",
    "reset_tabular",
]

"""
【统一结构化数据查询管理器：core/tabular/db_manager.py】
将本地 DuckDB（source="local"）与 workspace.yaml 中挂载的外部业务数据库统一收口，
对外提供 list_tables / describe_table / query 三个标准方法，并强制执行只读与表级 ACL 护栏。
"""

import sqlite3
from urllib.parse import unquote

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import Engine

from config import EXTERNAL_DATABASES, SQL_MAX_ROWS, SQL_TIMEOUT_SECONDS, TABULAR_ENABLED
from core.tabular.duckdb_store import DuckDBTableStore
from core.tabular.sql_guard import validate_readonly_sql


class DataQueryManager:
    """统一管理本地 DuckDB 表格与外部只读关系型数据库。"""

    def __init__(self, table_store: DuckDBTableStore, external_dbs: list[dict] | None = None) -> None:
        self.table_store = table_store
        self._db_configs: dict[str, dict] = {
            cfg["name"]: cfg for cfg in (external_dbs if external_dbs is not None else EXTERNAL_DATABASES)
        }
        self._engines: dict[str, Engine] = {}

    def _get_engine(self, source: str) -> tuple[Engine, dict]:
        if source not in self._db_configs:
            raise ValueError(f"未配置的数据源 '{source}'。")
        cfg = self._db_configs[source]
        if source not in self._engines:
            url = cfg["url"]
            if url.startswith("sqlite:///"):
                raw_path = unquote(url[len("sqlite:///") :])
                # OS / 驱动级只读打开 SQLite，防止任何写入发生
                self._engines[source] = create_engine(
                    "sqlite://",
                    creator=lambda p=raw_path: sqlite3.connect(
                        f"file:{p}?mode=ro",
                        uri=True,
                        timeout=SQL_TIMEOUT_SECONDS,
                        check_same_thread=False,
                    ),
                )
            else:
                connect_args = {}
                if url.startswith("postgresql") or url.startswith("postgres"):
                    connect_args["options"] = f"-c statement_timeout={SQL_TIMEOUT_SECONDS * 1000}"
                elif url.startswith("mysql"):
                    connect_args["read_timeout"] = SQL_TIMEOUT_SECONDS
                self._engines[source] = create_engine(url, pool_pre_ping=True, connect_args=connect_args)
        return self._engines[source], cfg

    @staticmethod
    def _is_table_allowed(table_name: str, cfg: dict) -> bool:
        low = table_name.lower()
        if cfg["deny_tables"] and low in cfg["deny_tables"]:
            return False
        if cfg["allow_tables"] and low not in cfg["allow_tables"]:
            return False
        return True

    def list_sources(self) -> list[str]:
        sources = ["local"] if TABULAR_ENABLED else []
        sources.extend(self._db_configs.keys())
        return sources

    def list_tables(self, source: str = "all", keyword: str = "") -> list[dict]:
        target = (source or "all").strip()
        kw = (keyword or "").strip().lower()
        results: list[dict] = []

        if TABULAR_ENABLED and target in {"all", "local"}:
            results.extend(self.table_store.list_tables())

        for db_name, cfg in self._db_configs.items():
            if target not in {"all", db_name}:
                continue
            engine, _ = self._get_engine(db_name)
            insp = inspect(engine)
            for tbl in sorted(insp.get_table_names()):
                if not self._is_table_allowed(tbl, cfg):
                    continue
                cols = [
                    {"name": c["name"], "type": str(c["type"])}
                    for c in insp.get_columns(tbl)
                ]
                results.append({
                    "source": db_name,
                    "table_name": tbl,
                    "origin": cfg.get("description") or f"外部数据库 {db_name}",
                    "row_count": None,
                    "columns": cols,
                    "title_note": "",
                })

        if kw:
            filtered: list[dict] = []
            for item in results:
                col_names = " ".join(c["name"] for c in item["columns"]).lower()
                haystack = f"{item['source']} {item['table_name']} {item['origin']} {col_names}".lower()
                if kw in haystack:
                    filtered.append(item)
            return filtered

        return results

    def describe_table(self, source: str, table_name: str) -> dict:
        src = (source or "").strip()
        tbl = (table_name or "").strip()
        if not src or not tbl:
            raise ValueError("必须同时指定数据源 `source` 和表名 `table_name`。")

        if src == "local":
            if not TABULAR_ENABLED:
                raise RuntimeError("当前工作区未启用本地表格引擎（tabular.enabled=false）。")
            info = self.table_store.describe_table(tbl)
            if not info:
                raise ValueError(f"在本地表格库 `local` 中未找到表 `{tbl}`。")
            return info

        engine, cfg = self._get_engine(src)
        insp = inspect(engine)
        available = {t.lower(): t for t in insp.get_table_names() if self._is_table_allowed(t, cfg)}
        actual_name = available.get(tbl.lower())
        if not actual_name:
            raise PermissionError(f"在数据源 `{src}` 中未找到表 `{tbl}`，或该表无权访问。")

        cols = [{"name": c["name"], "type": str(c["type"])} for c in insp.get_columns(actual_name)]
        quoted_tbl = f'"{actual_name}"' if engine.dialect.name != "mysql" else f"`{actual_name}`"

        with engine.connect() as conn:
            row_count = int(conn.execute(text(f"SELECT COUNT(*) FROM {quoted_tbl}")).scalar() or 0)
            res = conn.execute(text(f"SELECT * FROM {quoted_tbl} LIMIT 5"))
            col_names = list(res.keys())
            samples = [dict(zip(col_names, r)) for r in res.fetchall()]
            conn.rollback()

        return {
            "source": src,
            "table_name": actual_name,
            "origin": cfg.get("description") or f"外部数据库 {src}",
            "row_count": row_count,
            "columns": cols,
            "samples": samples,
            "title_note": "",
        }

    def describe_tables(self, source: str, table_names: list[str]) -> list[dict]:
        """
        批量查看多张表结构：外部库全程复用同一次连接（engine, cfg）、同一个 Inspector
        与 available 白名单字典、同一个 connection；逐表先过 ACL 校验，禁用表绝不读取
        任何列/行信息，仅返回 permission 错误标记。local 源则逐表走 describe_table。
        返回列表元素形如 {"table_name", "info"} 或 {"table_name", "error", "kind"}。
        """
        src = (source or "").strip()
        results: list[dict] = []
        if not table_names:
            return results

        if src == "local":
            for tbl in table_names:
                try:
                    results.append({
                        "table_name": tbl,
                        "info": self.describe_table(source=src, table_name=tbl),
                    })
                except Exception as exc:
                    kind = "permission" if isinstance(exc, PermissionError) else "error"
                    results.append({"table_name": tbl, "error": str(exc), "kind": kind})
            return results

        engine, cfg = self._get_engine(src)
        insp = inspect(engine)
        available = {t.lower(): t for t in insp.get_table_names() if self._is_table_allowed(t, cfg)}
        origin = cfg.get("description") or f"外部数据库 {src}"

        with engine.connect() as conn:
            for tbl in table_names:
                actual_name = available.get((tbl or "").strip().lower())
                if not actual_name:
                    results.append({
                        "table_name": tbl,
                        "error": f"在数据源 `{src}` 中未找到表 `{tbl}`，或该表无权访问。",
                        "kind": "permission",
                    })
                    continue
                try:
                    cols = [{"name": c["name"], "type": str(c["type"])} for c in insp.get_columns(actual_name)]
                    quoted_tbl = f'"{actual_name}"' if engine.dialect.name != "mysql" else f"`{actual_name}`"
                    row_count = int(conn.execute(text(f"SELECT COUNT(*) FROM {quoted_tbl}")).scalar() or 0)
                    res = conn.execute(text(f"SELECT * FROM {quoted_tbl} LIMIT 5"))
                    col_names = list(res.keys())
                    samples = [dict(zip(col_names, r)) for r in res.fetchall()]
                    conn.rollback()
                    results.append({
                        "table_name": tbl,
                        "info": {
                            "source": src,
                            "table_name": actual_name,
                            "origin": origin,
                            "row_count": row_count,
                            "columns": cols,
                            "samples": samples,
                            "title_note": "",
                        },
                    })
                except Exception as exc:
                    conn.rollback()
                    results.append({"table_name": tbl, "error": str(exc), "kind": "error"})
        return results

    def query(self, source: str, sql: str, max_rows: int = SQL_MAX_ROWS) -> dict:
        src = (source or "").strip()
        if not src:
            raise ValueError("必须指定数据源 `source`（如 `local` 或外部数据库别名）。")

        if src == "local":
            if not TABULAR_ENABLED:
                raise RuntimeError("当前工作区未启用本地表格引擎（tabular.enabled=false）。")
            return self.table_store.query(sql=sql, max_rows=max_rows)

        engine, cfg = self._get_engine(src)
        # 方言映射：sqlglot 需要精确方言才能正确解析（如 MySQL 反引号、Postgres 语法）
        dialect_map = {"postgresql": "postgres", "mysql": "mysql", "sqlite": "sqlite"}
        sqlglot_dialect = dialect_map.get(engine.dialect.name)
        cleaned_sql = validate_readonly_sql(
            sql,
            allowed_tables=cfg["allow_tables"] or None,
            denied_tables=cfg["deny_tables"] or None,
            dialect=sqlglot_dialect,
        )

        with engine.connect() as conn:
            if engine.dialect.name == "sqlite":
                conn.execute(text("PRAGMA query_only = ON"))
            elif engine.dialect.name in {"postgresql", "mysql"}:
                try:
                    conn.execute(text("SET TRANSACTION READ ONLY"))
                except Exception:
                    pass

            res = conn.execute(text(cleaned_sql))
            columns = list(res.keys())
            fetched = res.fetchmany(max_rows + 1)
            conn.rollback()

        truncated = len(fetched) > max_rows
        rows = [list(r) for r in fetched[:max_rows]]
        return {
            "source": src,
            "columns": columns,
            "rows": rows,
            "returned_rows": len(rows),
            "truncated": truncated,
        }

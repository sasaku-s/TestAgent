"""
【SQL 安全护栏：core/tabular/sql_guard.py】
四道确定性拦截防线：
1. 剥离注释与字面量后校验单语句（禁止分号多语句拼接）
2. 前缀强制只允许 SELECT / WITH，并拦截全部写操作/系统命令关键词
3. 拦截本地文件与环境变量读取函数（如 DuckDB read_csv_auto / getenv / pg_read_file）
4. 表级 ACL 白名单/黑名单校验（同时保护内部元数据表 _table_catalog）
"""

import re

_FORBIDDEN_KEYWORDS = {
    "INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "TRUNCATE",
    "CREATE", "REPLACE", "MERGE", "UPSERT", "GRANT", "REVOKE",
    "ATTACH", "DETACH", "COPY", "EXPORT", "IMPORT", "CALL",
    "EXEC", "EXECUTE", "PRAGMA", "SET", "RESET", "VACUUM",
    "LOAD", "INSTALL", "INTO",
}

_FORBIDDEN_FUNCTIONS = {
    "read_csv", "read_csv_auto", "read_parquet", "read_json", "read_json_auto",
    "read_json_objects", "read_text", "read_blob", "read_xlsx", "st_read",
    "parquet_scan", "csv_scan", "sqlite_scan", "postgres_scan", "mysql_scan",
    "iceberg_scan", "delta_scan", "glob", "getenv", "current_setting",
    "pg_read_file", "pg_ls_dir", "load_file",
}

_KEYWORD_RE = re.compile(
    r"\b(?:" + "|".join(sorted(_FORBIDDEN_KEYWORDS)) + r")\b",
    flags=re.IGNORECASE,
)
_FUNC_RE = re.compile(
    r"\b(?:" + "|".join(sorted(_FORBIDDEN_FUNCTIONS)) + r")\s*\(",
    flags=re.IGNORECASE,
)


def _strip_comments_and_literals(sql: str) -> tuple[str, str, str]:
    """
    状态机扫描 SQL：
    - cleaned_sql: 去掉 -- / /* */ 注释、保留字符串与标识符，用于最终执行
    - masked_no_str: 把单引号字符串替换为 ''（保留标识符），用于表名提取与函数检查
    - masked_struct: 同时把 "..." / `...` 标识符替换为 _ID_，避免字段名如 "update_time" 误报
    """
    n = len(sql)
    i = 0
    cleaned: list[str] = []
    no_str: list[str] = []
    struct: list[str] = []

    while i < n:
        ch = sql[i]
        nxt = sql[i + 1] if i + 1 < n else ""

        # 单行注释 -- ...
        if ch == "-" and nxt == "-":
            i += 2
            while i < n and sql[i] != "\n":
                i += 1
            cleaned.append(" ")
            no_str.append(" ")
            struct.append(" ")
            continue

        # 块注释 /* ... */
        if ch == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (sql[i] == "*" and sql[i + 1] == "/"):
                i += 1
            i += 2 if i + 1 < n else 1
            cleaned.append(" ")
            no_str.append(" ")
            struct.append(" ")
            continue

        # 单引号字符串字面量 '...'
        if ch == "'":
            start = i
            i += 1
            while i < n:
                if sql[i] == "'" and i + 1 < n and sql[i + 1] == "'":
                    i += 2
                elif sql[i] == "'":
                    i += 1
                    break
                else:
                    i += 1
            cleaned.append(sql[start:i])
            no_str.append("''")
            struct.append("''")
            continue

        # 双引号 / 反引号标识符 "..." 或 `...`
        if ch in ('"', "`"):
            quote = ch
            start = i
            i += 1
            while i < n:
                if sql[i] == quote and i + 1 < n and sql[i + 1] == quote:
                    i += 2
                elif sql[i] == quote:
                    i += 1
                    break
                else:
                    i += 1
            ident = sql[start:i]
            cleaned.append(ident)
            no_str.append(ident)
            struct.append("_ID_")
            continue

        cleaned.append(ch)
        no_str.append(ch)
        struct.append(ch)
        i += 1

    cleaned_sql = "".join(cleaned).strip()
    no_str_sql = "".join(no_str).strip()
    struct_sql = "".join(struct).strip()

    # 剥离最多一个末尾分号；若中间还存在分号，说明在拼接多条 SQL
    if cleaned_sql.endswith(";"):
        cleaned_sql = cleaned_sql[:-1].strip()
    if no_str_sql.endswith(";"):
        no_str_sql = no_str_sql[:-1].strip()
    if struct_sql.endswith(";"):
        struct_sql = struct_sql[:-1].strip()

    if ";" in struct_sql:
        raise ValueError("安全拦截：禁止在单次查询中拼接多条 SQL 语句（检测到多余分号）。")

    return cleaned_sql, no_str_sql, struct_sql


def _extract_table_refs(no_str_sql: str) -> set[str]:
    """提取 SQL 中 FROM / JOIN 涉及的物理表名（排除 WITH CTE 别名与子查询括号）。"""
    cte_names: set[str] = set()
    if re.match(r"^\s*WITH\b", no_str_sql, flags=re.IGNORECASE):
        for m in re.finditer(
            r"(?:\bWITH\b|,)\s*([`\"\[]?[A-Za-z0-9_\u4e00-\u9fff]+[`\"\]]?)\s+AS\s*\(",
            no_str_sql,
            flags=re.IGNORECASE,
        ):
            cte = m.group(1).strip('`"[]').lower()
            if cte:
                cte_names.add(cte)

    refs: set[str] = set()
    for m in re.finditer(
        r"\b(?:FROM|JOIN)\s+([^\s,;()]+)",
        no_str_sql,
        flags=re.IGNORECASE,
    ):
        raw_ref = m.group(1).strip()
        if not raw_ref or raw_ref.startswith("("):
            continue
        # 处理 schema.table，取最后一段表名并去引号
        parts = raw_ref.split(".")
        tbl = parts[-1].strip('`"[]').lower()
        if tbl and tbl not in cte_names:
            refs.add(tbl)
    return refs


def check_table_acl(
    no_str_sql: str,
    allowed_tables: set[str] | None = None,
    denied_tables: set[str] | None = None,
) -> None:
    """校验 SQL 访问的表是否在允许范围内，并强制保护内部目录表 _table_catalog。"""
    refs = _extract_table_refs(no_str_sql)
    if "_table_catalog" in refs:
        raise PermissionError("安全拦截：禁止直接访问系统内部元数据表 `_table_catalog`。")

    denied = {t.lower() for t in (denied_tables or set())}
    allowed = {t.lower() for t in (allowed_tables or set())}

    for tbl in refs:
        if tbl in denied:
            raise PermissionError(f"安全拦截：数据表 `{tbl}` 已被管理员设为禁止访问。")
        if allowed and tbl not in allowed:
            raise PermissionError(f"安全拦截：数据表 `{tbl}` 不在允许访问的白名单内。")


def validate_readonly_sql(
    sql: str,
    allowed_tables: set[str] | None = None,
    denied_tables: set[str] | None = None,
) -> str:
    """执行全部 SQL 只读与权限护栏校验，通过后返回清理注释后的可执行 SQL。"""
    if not sql or not sql.strip():
        raise ValueError("SQL 语句不能为空。")

    cleaned_sql, no_str_sql, struct_sql = _strip_comments_and_literals(sql)
    if not cleaned_sql:
        raise ValueError("SQL 语句不能为空。")

    first_token_match = re.match(r"^\s*([A-Za-z]+)\b", struct_sql)
    first_kw = first_token_match.group(1).upper() if first_token_match else ""
    if first_kw not in {"SELECT", "WITH"}:
        raise ValueError("安全拦截：仅允许执行 SELECT / WITH 只读查询语句。")

    if kw_match := _KEYWORD_RE.search(struct_sql):
        raise PermissionError(f"安全拦截：检测到禁止使用的 SQL 关键词 `{kw_match.group(0).upper()}`。")

    if fn_match := _FUNC_RE.search(no_str_sql):
        raise PermissionError(
            f"安全拦截：禁止调用数据库本地文件或系统环境读取函数 `{fn_match.group(0).rstrip('(').strip()}`。"
        )

    check_table_acl(no_str_sql, allowed_tables=allowed_tables, denied_tables=denied_tables)
    return cleaned_sql

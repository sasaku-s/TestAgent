"""
【SQL 安全护栏：core/tabular/sql_guard.py】
五道确定性拦截防线：
1. 剥离注释与字面量后校验单语句（禁止分号多语句拼接），前缀强制 SELECT / WITH
2. 前置正则快筛：拦截全部写操作/系统命令关键词与常见本地文件读取函数
3. sqlglot AST 白名单校验（Fail-closed）：
   - 根节点只允许 SELECT 或集合运算（Union/Intersect/Except，叶子递归校验）
   - 全量提取 exp.Table 节点（JOIN、逗号隐式连接、子查询全部覆盖），CTE 遮蔽防御
   - 系统 schema / 元数据表 / 表值函数 / 路径直读硬黑名单
   - 函数调用 AST 拦截（含 Anonymous 与具名函数、系统函数前缀）
4. 表级 ACL 白名单/黑名单校验（同时保护内部元数据表 _table_catalog）
5. 校验通过后返回原始 cleaned_sql（去注释、去末尾分号），绝不返回 AST 重写后的语句
"""

import re

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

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

# 系统函数前缀：一律拦截，防止元数据与文件探测类函数换皮绕过
_FORBIDDEN_FUNCTION_PREFIXES = (
    "duckdb_", "pragma_", "sqlite_", "pg_read_", "pg_ls_", "pg_stat_",
)

# 系统 schema：禁止访问（防探测全库结构）
_DENIED_SCHEMAS = {"information_schema", "pg_catalog", "mysql", "performance_schema", "sys"}
# 系统表 / 内部元数据表：禁止访问
_DENIED_SYSTEM_TABLES = {"_table_catalog", "sqlite_master", "sqlite_schema", "sqlite_temp_master"}
# 系统表前缀：一律拦截
_DENIED_TABLE_PREFIXES = ("duckdb_", "pragma_", "sqlite_")

# 表名中出现这些字符视为文件路径探测（Windows 盘符、分隔符、通配符等）
_PATH_CHARS = set('\\/:*?"<>|')

_KEYWORD_RE = re.compile(
    r"\b(?:" + "|".join(
        r"REPLACE(?!\s*\()" if kw == "REPLACE" else kw
        for kw in sorted(_FORBIDDEN_KEYWORDS)
    ) + r")\b",
    flags=re.IGNORECASE,
)
_FUNC_RE = re.compile(
    r"\b(?:" + "|".join(sorted(_FORBIDDEN_FUNCTIONS)) + r")\s*\(",
    flags=re.IGNORECASE,
)

# 允许的根节点：SELECT 或集合运算
_ALLOWED_ROOTS = (exp.Select, exp.Union, exp.Intersect, exp.Except)


def _strip_comments_and_literals(sql: str) -> tuple[str, str, str]:
    """
    状态机扫描 SQL：
    - cleaned_sql: 去掉 -- / /* */ 注释、保留字符串与标识符，用于最终执行
    - masked_no_str: 把单引号字符串替换为 ''（保留标识符），用于前置正则检查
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
    """提取 SQL 中 FROM / JOIN 涉及的物理表名（排除 WITH CTE 别名与子查询括号）。

    仅供外部兼容旧调用，主校验链路已迁移到 sqlglot AST 提取。
    """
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
    """校验 SQL 访问的表是否在允许范围内，并强制保护内部目录表 _table_catalog。

    仅供外部兼容旧调用，主校验链路已迁移到 sqlglot AST 提取。
    """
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


def _unwrap_parens(node) -> object:
    """剥掉括号 / 子查询包装，取真正的表达式节点。"""
    while isinstance(node, (exp.Paren, exp.Subquery)):
        node = node.this
    return node


def _require_plain_select_projections(select_node: exp.Select) -> None:
    """裸 SELECT（无任何列/表达式）没有执行意义，统一拒绝。"""
    if not select_node.args.get("expressions"):
        raise ValueError("安全拦截：SELECT 语句缺少查询列。")


def _check_select_node(select_node) -> None:
    """校验单个 Select 叶节点：禁止写语义/锁语义子句，且必须带查询列。"""
    if select_node.args.get("into"):
        raise PermissionError("安全拦截：禁止使用 SELECT ... INTO 写出语句。")
    if select_node.args.get("locks"):
        raise PermissionError("安全拦截：禁止使用 FOR UPDATE 等锁表子句。")
    _require_plain_select_projections(select_node)


def _check_root_node(ast) -> None:
    """第 1 层：根节点白名单。只允许 Select / Union / Intersect / Except，且叶子必须全部是 Select。"""
    root = _unwrap_parens(ast)

    if isinstance(root, exp.Select):
        _check_select_node(root)
        return

    if isinstance(root, _ALLOWED_ROOTS):
        # 集合运算：递归校验左右分支（分支可能是括号/子查询包裹的 Select 或再嵌套的集合运算）
        def _check_branch(branch) -> None:
            branch = _unwrap_parens(branch)
            if isinstance(branch, exp.Select):
                _check_select_node(branch)
                return
            if isinstance(branch, (exp.Union, exp.Intersect, exp.Except)):
                _check_branch(branch.this)
                _check_branch(branch.expression)
                return
            raise ValueError("安全拦截：集合运算的分支只允许普通 SELECT 查询。")

        _check_branch(root.this)
        _check_branch(root.expression)
        return

    raise ValueError("安全拦截：仅允许执行 SELECT / WITH 只读查询语句。")


def _collect_cte_scopes(node, visible_ctes: set[str], allowed_tables: set[str] | None, denied_tables: set[str] | None) -> set[str]:
    """
    词法作用域处理 WITH 子句，返回本节点完成后可见的 CTE 名集合。

    - 非递归 CTE：定义体先在「不含当前别名」的可见集下校验（自引用即物理表，必须过 ACL），
      校验通过后别名才对后续兄弟 CTE 与主查询体可见；
    - 递归 CTE（WITH RECURSIVE）：别名须先过系统表 / 黑名单重名检查（不与白名单一刀切比对，
      合法递归别名不在物理表白名单属正常）：
      * 定义体为 Union：左支锚点在「不含别名」的 current 下校验（锚点偷查敏感表照样被拦），
        右支递归步在「含别名」的 current | {alias} 下校验；
      * 定义体非 Union：不把别名加入可见集，定义体整体按 current 校验。
    """
    current = set(visible_ctes)
    recursive = bool(node.args.get("recursive"))

    denied = None
    if denied_tables is not None:
        denied = {t.strip().strip('"`[]').lower() for t in denied_tables}

    for cte in node.expressions:
        alias_node = cte.args.get("alias")
        alias = ""
        if alias_node is not None:
            alias = str(alias_node.name or "").strip().strip('"`[]').lower()

        if alias:
            if (
                alias in _DENIED_SYSTEM_TABLES
                or any(alias.startswith(prefix) for prefix in _DENIED_TABLE_PREFIXES)
            ):
                raise PermissionError(
                    f"安全拦截：CTE 别名 `{alias}` 与受保护的系统元数据表重名。"
                )
            if recursive and denied and alias in denied:
                raise PermissionError(
                    f"安全拦截：递归 CTE 别名 `{alias}` 已被管理员设为禁止访问。"
                )

        if recursive and alias:
            cte_body = _unwrap_parens(cte.this)
            if isinstance(cte_body, exp.Union):
                # 锚点分支：可见集不含别名；递归步：别名可见
                _validate_table_scope(cte_body.this, set(current), allowed_tables, denied_tables)
                _validate_table_scope(
                    cte_body.expression, current | {alias}, allowed_tables, denied_tables
                )
            else:
                _validate_table_scope(cte.this, set(current), allowed_tables, denied_tables)
        else:
            _validate_table_scope(cte.this, set(current), allowed_tables, denied_tables)

        if alias:
            current.add(alias)
    return current


def _validate_table_scope(node, visible_ctes: set[str], allowed_tables: set[str] | None, denied_tables: set[str] | None) -> None:
    """按词法作用域递归遍历 AST，对所有物理表引用执行黑名单 + ACL 校验。"""
    if node is None:
        return

    if isinstance(node, exp.With):
        _collect_cte_scopes(node, visible_ctes, allowed_tables, denied_tables)
        return

    if isinstance(node, exp.Table):
        _check_table_ref(node, visible_ctes, allowed_tables, denied_tables)
        return

    args = node.args
    # sqlglot 因 Python 保留字将 WITH 参数命名为 with_（部分版本为 with），需兼容两种键
    with_node = None
    for key in ("with", "with_"):
        candidate = args.get(key)
        if isinstance(candidate, exp.With):
            with_node = candidate
            break

    if with_node is not None:
        current = _collect_cte_scopes(with_node, visible_ctes, allowed_tables, denied_tables)
        rest = [v for k, v in args.items() if k not in ("with", "with_")]
    else:
        current = visible_ctes
        rest = list(args.values())

    for value in rest:
        if isinstance(value, exp.Expression):
            _validate_table_scope(value, current, allowed_tables, denied_tables)
        elif isinstance(value, (list, tuple)):
            for item in value:
                if isinstance(item, exp.Expression):
                    _validate_table_scope(item, current, allowed_tables, denied_tables)


def _check_table_ref(
    table: exp.Table,
    visible_ctes: set[str],
    allowed_tables: set[str] | None,
    denied_tables: set[str] | None,
) -> None:
    """校验单个表引用节点：路径探测、CTE 遮蔽防御、系统元数据黑名单、表级 ACL。"""
    this = table.this
    # DuckDB 如 FROM read_csv_auto(...) / FROM func(...)：表节点挂的是函数表达式，直接拦截
    if not isinstance(this, exp.Identifier):
        raise PermissionError(
            "安全拦截：禁止访问文件路径字面量或表值函数扫描类数据源。"
        )

    catalog = str(table.catalog or "").strip().strip('"`[]').lower()
    schema = str(table.db or "").strip().strip('"`[]').lower()
    tbl = str(table.name or "").strip().strip('"`[]').lower()
    if not tbl:
        raise PermissionError("安全拦截：检测到无名的表引用节点。")

    # 文件路径探测兜底：正常 schema.table 的 `.` 已拆进 table.db，
    # 纯表名绝不应含 `.`；sqlglot 会把 FROM 'salaries.csv' 规整成带引号标识符
    if "." in tbl or tbl.startswith(".") or any(ch in _PATH_CHARS for ch in tbl):
        raise PermissionError(
            f"安全拦截：禁止访问文件路径类数据源 `{tbl}`。"
        )

    # 防同名 CTE 遮蔽绕过：只有不带 schema/catalog 前缀且在当前词法作用域可见时才豁免
    if not catalog and not schema and tbl in visible_ctes:
        return

    if catalog in _DENIED_SCHEMAS or schema in _DENIED_SCHEMAS:
        raise PermissionError(
            f"安全拦截：禁止访问系统元数据 schema `{catalog or schema}`。"
        )
    if tbl in _DENIED_SYSTEM_TABLES or any(
        tbl.startswith(prefix) for prefix in _DENIED_TABLE_PREFIXES
    ):
        raise PermissionError(f"安全拦截：数据表 `{tbl}` 属于受保护的系统元数据表。")

    if denied_tables is not None:
        denied = {t.strip().strip('"`[]').lower() for t in denied_tables}
        if denied and tbl in denied:
            raise PermissionError(f"安全拦截：数据表 `{tbl}` 已被管理员设为禁止访问。")

    if allowed_tables is not None:
        allowed = {t.strip().strip('"`[]').lower() for t in allowed_tables}
        if allowed and tbl not in allowed:
            raise PermissionError(
                f"安全拦截：数据表 `{tbl}` 不在允许访问的白名单内（AST 校验）。"
            )


def _get_function_names(func_node) -> set[str]:
    """尽量取全函数节点的候选名称（小写），供黑名单比对。"""
    names: set[str] = set()
    for attr in ("name", "sql_name"):
        try:
            val = getattr(func_node, attr, None)
            val = val() if callable(val) else val
            if isinstance(val, str) and val.strip():
                names.add(val.strip().strip('"`[]').lower())
        except Exception:
            continue
    this = getattr(func_node, "this", None)
    if isinstance(this, exp.Identifier):
        names.add(str(this.name).strip().lower())
    return names


def _check_functions(ast) -> None:
    """第 3 层：函数调用黑名单（含系统函数前缀、文件读取、环境探测）。"""
    for func in ast.find_all(exp.Func):
        for name in _get_function_names(func):
            if name in _FORBIDDEN_FUNCTIONS or any(
                name.startswith(prefix) for prefix in _FORBIDDEN_FUNCTION_PREFIXES
            ):
                raise PermissionError(f"安全拦截：禁止调用函数 `{name}`。")

    # Lateral / 表值函数直接包裹表达式的形式兜底
    for lateral in ast.find_all(exp.Lateral):
        this = _unwrap_parens(lateral.this)
        if this is not None and not isinstance(this, (exp.Select, exp.Subquery)):
            raise PermissionError("安全拦截：禁止在 LATERAL 中调用非子查询表达式。")


def _check_tables(ast, allowed_tables: set[str] | None, denied_tables: set[str] | None) -> None:
    """第 2 层：按词法作用域遍历全量表引用 + CTE 遮蔽防御 + 系统元数据黑名单 + 表级 ACL。"""
    _validate_table_scope(ast, set(), allowed_tables, denied_tables)


def validate_readonly_sql(
    sql: str,
    allowed_tables: set[str] | None = None,
    denied_tables: set[str] | None = None,
    dialect: str | None = None,
) -> str:
    """执行全部 SQL 只读与权限护栏校验，通过后返回清理注释后的原始可执行 SQL。"""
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

    # 字符串字面量直接充当表源（DuckDB FROM 'x.csv' / JOIN 'x.db'）：掩码后表现为 FROM ''
    if re.search(r"\b(?:FROM|JOIN)\s*''", no_str_sql, flags=re.IGNORECASE):
        raise PermissionError("安全拦截：禁止将字符串字面量路径当作数据源直接读取。")

    # 二次解析掩码语句兜底：单引号字面量在任何位置（FROM/JOIN/多层逗号连接/子查询）充当
    # 表源，在 no_str_sql 的 AST 里都会成为空名 Table 节点，统一精准拦截且不误杀普通字面量
    try:
        masked_statements = [s for s in sqlglot.parse(no_str_sql, read=dialect) if s is not None]
        for statement in masked_statements:
            for table_node in statement.find_all(exp.Table):
                this = table_node.this
                if isinstance(this, exp.Identifier) and not str(this.name or "").strip():
                    raise PermissionError(
                        "安全拦截：禁止将字符串字面量路径当作数据源直接读取。"
                    )
                if not isinstance(this, exp.Identifier):
                    raise PermissionError(
                        "安全拦截：禁止访问表值函数扫描类或路径类数据源。"
                    )
    except SqlglotError:
        pass  # 掩码解析失败不影响主链路（cleaned_sql 的解析失败已在下方统一拦截）

    # sqlglot AST 白名单校验（解析失败视为拒绝，Fail-closed）
    try:
        statements = [s for s in sqlglot.parse(cleaned_sql, read=dialect) if s is not None]
    except SqlglotError:
        raise ValueError("安全拦截：无法解析的 SQL 语句，已拒绝执行。")

    if len(statements) != 1:
        raise ValueError("安全拦截：单次查询仅允许一条 SQL 语句。")
    ast = statements[0]

    _check_root_node(ast)
    _check_tables(ast, allowed_tables, denied_tables)
    _check_functions(ast)

    return cleaned_sql

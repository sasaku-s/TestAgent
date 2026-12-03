"""结构化表格与外部数据库只读查询工具：list_data_tables / describe_table / query_data_table。"""

from langchain_core.tools import tool

from core.tabular import get_data_manager


def _format_markdown_table(columns: list[str], rows: list[list]) -> str:
    if not columns:
        return "（查询成功，但未返回任何列）"
    header = "| " + " | ".join(str(c) for c in columns) + " |"
    sep = "| " + " | ".join("---" for _ in columns) + " |"
    body = []
    for row in rows:
        cells = [
            "" if v is None else str(v).replace("\n", " ").replace("|", "\\|")
            for v in row
        ]
        body.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, sep, *body])


@tool
def list_data_tables(source: str = "all", keyword: str = "") -> str:
    """
    列出当前工作区可用的结构化数据表（包括本地 Excel/CSV 导入的 local 表，以及挂载的外部只读业务数据库表）。
    参数：
    - source: 数据源名称，默认 "all"（查看全部）；可传 "local" 或外部数据库别名（如 "erp"）。
    - keyword: 可选关键词，按表名、来源或字段名过滤。
    """
    try:
        tables = get_data_manager().list_tables(source=source, keyword=keyword)
    except Exception as exc:
        return f"列出数据表失败：{exc}"

    if not tables:
        if keyword and keyword.strip():
            try:
                all_tables = get_data_manager().list_tables(source=source, keyword="")
            except Exception:
                all_tables = []
            if all_tables:
                names_str = "、".join(f"`{t['table_name']}`" for t in all_tables[:20])
                suffix = f" 等共 {len(all_tables)} 张" if len(all_tables) > 20 else f" 共 {len(all_tables)} 张"
                return (
                    f"未找到包含关键词 `{keyword.strip()}` 的数据表（该表可能不存在或未开放访问权限）。"
                    f"当前可用数据表{suffix}：{names_str}。请勿重复换关键词试探。"
                )
        return "当前没有可用的结构化数据表。"

    lines = []
    for item in tables:
        col_names = ", ".join(c["name"] for c in item["columns"][:12])
        if len(item["columns"]) > 12:
            col_names += f" ...（共 {len(item['columns'])} 列）"
        cnt_str = f"{item['row_count']} 行" if item["row_count"] is not None else "外部实时表"
        lines.append(
            f"- [{item['source']}] `{item['table_name']}`（{cnt_str}，来源：{item['origin']}）\n"
            f"  字段：{col_names}"
        )
    return "\n".join(lines)


@tool
def describe_table(source: str, table_name: str) -> str:
    """
    查看指定数据表的精确字段类型、总行数和前 5 行真实样例。
    写 SQL 前请务必先调用本工具确认列名、数据类型和枚举值格式（如日期或状态写法），禁止盲猜列名。
    """
    try:
        info = get_data_manager().describe_table(source=source, table_name=table_name)
    except Exception as exc:
        return f"查看表结构失败：{exc}"

    col_lines = "\n".join(f"- `{c['name']}` ({c['type']})" for c in info["columns"])
    samples = info.get("samples") or []
    if samples:
        cols = [c["name"] for c in info["columns"]]
        sample_rows = [[s.get(c, "") for c in cols] for s in samples]
        sample_md = _format_markdown_table(cols, sample_rows)
    else:
        sample_md = "（暂无样例行）"

    note_line = f"表格备注：{info['title_note']}\n" if info.get("title_note") else ""
    return (
        f"数据源：`{info['source']}` | 表名：`{info['table_name']}` | 总行数：{info['row_count']}\n"
        f"来源：{info['origin']}\n"
        f"{note_line}"
        f"字段结构：\n{col_lines}\n\n"
        f"前 {len(samples)} 行真实样例：\n{sample_md}"
    )


@tool
def query_data_table(source: str, sql: str) -> str:
    """
    在指定数据源上执行只读 SQL 查询（仅支持单条 SELECT 或 WITH ... SELECT 语句，自动限制最多返回 50 行）。
    适用场景：Excel/CSV 台账或业务数据库的精确求和（SUM）、计数（COUNT）、分组汇总（GROUP BY）、排序与条件筛选。
    参数：
    - source: 数据源名称（如 "local" 或外部数据库别名）。
    - sql: 标准只读 SQL 语句；若中文或带空格列名建议用双引号包裹，例如 SELECT SUM("金额") FROM "台账表"。
    """
    try:
        res = get_data_manager().query(source=source, sql=sql)
    except Exception as exc:
        return f"SQL 执行被拦截或出错：{exc}\n请检查数据源名、表名、字段名或只读 SQL 语法后重试。"

    if not res["rows"]:
        return f"查询成功（数据源：`{res['source']}`），但没有命中任何记录（0 行）。"

    table_md = _format_markdown_table(res["columns"], res["rows"])
    trunc_note = "（结果超过上限，仅展示前 50 行；如需完整汇总请改用 GROUP BY 或聚合函数）" if res["truncated"] else ""
    return (
        f"查询结果（数据源：`{res['source']}`，返回 {res['returned_rows']} 行）{trunc_note}：\n\n"
        f"{table_md}"
    )


def build_sql_tools() -> list:
    return [list_data_tables, describe_table, query_data_table]

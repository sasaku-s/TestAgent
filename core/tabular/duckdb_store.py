"""
【本地表格引擎：core/tabular/duckdb_store.py】
将文档目录与上传目录中的 .xlsx / .csv 自动清洗后增量同步到本机 DuckDB，
并生成结构名片（Schema Card）供向量库发现。
"""

import csv
import datetime
import fnmatch
import hashlib
import io
import json
import logging
import re
import threading
import time
from pathlib import Path

import duckdb
import pandas as pd

from config import (
    DOCS_DIRS,
    DUCKDB_PATH,
    EXCLUDE_PATTERNS,
    INCLUDE_DIRS,
    SQL_MAX_ROWS,
    TABULAR_EXTS,
    UPLOAD_DIR,
)
from core.file_manifest import (
    commit_file_hash,
    inspect_file_hash,
    load_manifest,
    prune_manifest,
    save_manifest,
)
from core.tabular.sql_guard import validate_readonly_sql

logger = logging.getLogger("rag_agent")

TABULAR_MANIFEST_FILENAME = "_tabular_manifest.json"
_SUMMARY_LABELS = {"合计", "总计", "小计", "total", "grand total", "subtotal"}


def _read_text_fallback(path: Path) -> str:
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _matches_exclude(rel_path: str, file_path: Path, patterns: list[str]) -> bool:
    for pat in patterns:
        if (
            fnmatch.fnmatch(rel_path, pat)
            or fnmatch.fnmatch(file_path.name, pat)
            or fnmatch.fnmatch(file_path.stem, pat)
        ):
            return True
    return False


def _clean_cell(val):
    if val is None:
        return ""
    if isinstance(val, (int, float, datetime.date, datetime.datetime)):
        return val
    return str(val).strip()


def _is_pure_number(val) -> bool:
    if isinstance(val, (int, float)):
        return True
    s = str(val).strip().replace(",", "").replace("¥", "").replace("￥", "").replace("$", "")
    if not s:
        return False
    try:
        float(s)
        return True
    except ValueError:
        return False


def _sanitize_col_names(raw_headers: list) -> list[str]:
    seen: dict[str, int] = {}
    cleaned: list[str] = []
    for idx, h in enumerate(raw_headers):
        name = re.sub(r"[\s\"'`]+", "_", str(h).strip()).strip("_")
        if not name:
            name = f"col_{idx + 1}"
        base = name
        if base in seen:
            seen[base] += 1
            name = f"{base}_{seen[base]}"
        else:
            seen[base] = 1
        cleaned.append(name)
    return cleaned


def _coerce_series(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_datetime64_any_dtype(series):
        return series

    non_empty = [str(v).strip() for v in series.tolist() if v is not None and str(v).strip() != ""]
    if not non_empty:
        return series.replace("", pd.NA)

    # 保护带前导零的编号（如 "0012"、"008"），不强转为整数
    if any(re.match(r"^0\d+$", v) for v in non_empty):
        return series.replace("", pd.NA)

    stripped_vals = [
        re.sub(r"[¥￥$,\s]", "", str(v).strip()) if (v is not None and str(v).strip() != "") else ""
        for v in series.tolist()
    ]
    numeric_candidate = pd.to_numeric(
        pd.Series([v if v != "" else None for v in stripped_vals]),
        errors="coerce",
    )
    parsed_count = int(numeric_candidate.notna().sum())
    if parsed_count / len(non_empty) >= 0.85:
        non_na = numeric_candidate.dropna()
        if not non_na.empty and (non_na % 1 == 0).all() and numeric_candidate.isna().sum() == 0:
            return numeric_candidate.astype("int64")
        return numeric_candidate.astype("float64")

    return series.replace("", pd.NA)


def _rows_to_clean_df(raw_rows: list[list]) -> tuple[pd.DataFrame | None, dict]:
    """
    清洗脏 Excel/CSV 二维数组：
    1. 跳过顶部合并大标题与空行，自动识别真实表头行
    2. 去掉全空列与末尾“合计/总计”汇总行（防 SUM 翻倍）
    3. 智能推断数值列（跳过带前导零的编码）
    """
    rows = [[_clean_cell(c) for c in r] for r in raw_rows]
    rows = [r for r in rows if any(c != "" for c in r)]
    if len(rows) < 2:
        return None, {}

    probe = rows[: min(10, len(rows))]
    max_width = max(sum(1 for c in r if c != "") for r in probe)
    min_hdr_cols = 1 if max_width <= 1 else max(2, int(max_width * 0.6))

    hdr_idx = 0
    for idx, r in enumerate(probe):
        non_empty = [c for c in r if c != ""]
        if len(non_empty) >= min_hdr_cols and not all(_is_pure_number(c) for c in non_empty):
            hdr_idx = idx
            break

    title_parts = [
        " ".join(str(c) for c in r if c != "").strip()
        for r in rows[:hdr_idx]
        if any(c != "" for c in r)
    ]
    title_note = " | ".join(title_parts)

    raw_hdr = rows[hdr_idx]
    data_rows = rows[hdr_idx + 1 :]
    if not data_rows:
        return None, {}

    # 对齐列宽
    width = max(len(raw_hdr), max(len(r) for r in data_rows))
    padded_hdr = list(raw_hdr) + [""] * (width - len(raw_hdr))
    padded_data = [list(r) + [""] * (width - len(r)) for r in data_rows]

    # 去掉表头和数据全为空的列
    keep_cols = [
        col_i
        for col_i in range(width)
        if padded_hdr[col_i] != "" or any(r[col_i] != "" for r in padded_data)
    ]
    if not keep_cols:
        return None, {}

    final_hdr = _sanitize_col_names([padded_hdr[i] for i in keep_cols])
    final_data = [[r[i] for i in keep_cols] for r in padded_data]

    # 剔除末尾最多 3 行内的“合计 / 总计”汇总行
    stripped_summary = 0
    while final_data and stripped_summary < 3:
        tail = final_data[-1]
        first_val = next((str(c).strip().lower() for c in tail if c != ""), "")
        if first_val in _SUMMARY_LABELS:
            final_data.pop()
            stripped_summary += 1
        else:
            break

    if not final_data:
        return None, {}

    df = pd.DataFrame(final_data, columns=final_hdr)
    for col in df.columns:
        df[col] = _coerce_series(df[col])

    meta = {"title_note": title_note, "stripped_summary_rows": stripped_summary}
    return df, meta


def _make_table_name(stem: str, sheet_name: str, single_sheet: bool) -> str:
    clean_stem = re.sub(r"[^A-Za-z0-9_\u4e00-\u9fff]+", "_", stem).strip("_")
    clean_sheet = re.sub(r"[^A-Za-z0-9_\u4e00-\u9fff]+", "_", sheet_name).strip("_")
    if single_sheet or sheet_name.lower() in {"sheet1", "sheet", "表格"} or not clean_sheet:
        base = clean_stem
    else:
        base = f"{clean_stem}__{clean_sheet}"
    if not base or base[0].isdigit():
        base = f"t_{base}"
    return base


class DuckDBTableStore:
    """基于 DuckDB 的本地 Excel/CSV 表格引擎（短连接 + 线程锁，避免 Windows 文件锁冲突）。"""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path or DUCKDB_PATH
        self._lock = threading.Lock()

    def _ensure_catalog(self, conn: duckdb.DuckDBPyConnection) -> None:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS _table_catalog (
                table_name VARCHAR PRIMARY KEY,
                source_file VARCHAR NOT NULL,
                sheet_name VARCHAR NOT NULL,
                file_hash VARCHAR NOT NULL,
                row_count BIGINT NOT NULL,
                columns_json VARCHAR NOT NULL,
                sample_json VARCHAR NOT NULL,
                title_note VARCHAR DEFAULT '',
                updated_at BIGINT NOT NULL
            )
            """
        )

    def _ensure_db_initialized(self) -> None:
        if self.db_path.exists():
            return
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with duckdb.connect(str(self.db_path), read_only=False) as conn:
            self._ensure_catalog(conn)

    def _collect_tabular_files(self) -> list[tuple[str, Path]]:
        files: list[tuple[str, Path]] = []
        scan_groups: list[tuple[Path, list[Path], str, bool]] = []
        multi_roots = len(DOCS_DIRS) > 1
        for root_dir in DOCS_DIRS:
            if not root_dir.exists():
                continue
            prefix = f"{root_dir.name}/" if multi_roots else ""
            if INCLUDE_DIRS:
                candidate_dirs = [root_dir / name for name in INCLUDE_DIRS if (root_dir / name).exists()]
                scan_dirs = candidate_dirs if candidate_dirs else [root_dir]
            else:
                scan_dirs = [root_dir]
            scan_groups.append((root_dir, scan_dirs, prefix, True))

        if UPLOAD_DIR.exists():
            scan_groups.append((UPLOAD_DIR, [UPLOAD_DIR], "uploads/", False))

        for root_dir, folders, prefix, apply_exclude in scan_groups:
            for folder in folders:
                for doc_file in sorted(folder.rglob("*")):
                    if not doc_file.is_file() or doc_file.name.startswith("~$"):
                        continue
                    if doc_file.suffix.lower() not in TABULAR_EXTS:
                        continue
                    rel_inside = doc_file.relative_to(root_dir).as_posix()
                    rel_path = f"{prefix}{rel_inside}"
                    if apply_exclude and _matches_exclude(rel_inside, doc_file, EXCLUDE_PATTERNS):
                        continue
                    files.append((rel_path, doc_file))
        return files

    @staticmethod
    def _parse_file_sheets(path: Path) -> list[tuple[str, pd.DataFrame, dict]]:
        suffix = path.suffix.lower()
        sheets: list[tuple[str, list[list]]] = []

        if suffix == ".csv":
            text = _read_text_fallback(path)
            sheets.append(("表格", list(csv.reader(io.StringIO(text)))))
        elif suffix == ".xlsx":
            import openpyxl

            wb = openpyxl.load_workbook(str(path), read_only=True, data_only=True)
            try:
                for ws in wb.worksheets:
                    sheets.append((ws.title, [list(r) for r in ws.iter_rows(values_only=True)]))
            finally:
                wb.close()

        single_sheet = len(sheets) <= 1
        parsed: list[tuple[str, pd.DataFrame, dict]] = []
        for sheet_name, raw_rows in sheets:
            df, meta = _rows_to_clean_df(raw_rows)
            if df is not None and not df.empty:
                meta["single_sheet"] = single_sheet
                parsed.append((sheet_name, df, meta))
        return parsed

    def sync(self) -> dict:
        """增量同步文档目录与上传目录中的所有 .xlsx / .csv 文件到 DuckDB。"""
        with self._lock:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            manifest_path = self.db_path.parent / TABULAR_MANIFEST_FILENAME
            manifest = load_manifest(manifest_path)
            tabular_files = self._collect_tabular_files()

            updated_files = 0
            skipped_files = 0
            failed_files = 0

            with duckdb.connect(str(self.db_path), read_only=False) as conn:
                self._ensure_catalog(conn)
                rows = conn.execute(
                    "SELECT source_file, table_name, file_hash FROM _table_catalog"
                ).fetchall()
                existing_by_source: dict[str, dict] = {}
                used_table_names: set[str] = set()
                for src, tbl, fhash in rows:
                    entry = existing_by_source.setdefault(src, {"hash": fhash, "tables": []})
                    entry["tables"].append(tbl)
                    used_table_names.add(tbl)

                current_sources: set[str] = set()
                for rel_path, file_path in tabular_files:
                    current_sources.add(rel_path)
                    file_hash, _, candidate_entry = inspect_file_hash(manifest, rel_path, file_path)

                    if rel_path in existing_by_source and existing_by_source[rel_path]["hash"] == file_hash:
                        commit_file_hash(manifest, rel_path, candidate_entry)
                        skipped_files += 1
                        continue

                    try:
                        parsed_sheets = self._parse_file_sheets(file_path)
                    except Exception as exc:
                        logger.warning("tabular_parse_failed file=%s err=%s", rel_path, exc)
                        failed_files += 1
                        continue

                    # 事务包裹单文件入库：任一环节失败整体回滚，且不更新该文件的 manifest 条目
                    saved_used_names: set[str] | None = None
                    try:
                        conn.execute("BEGIN TRANSACTION")
                        saved_used_names = set(used_table_names)
                        # 清理该文件原来的旧表
                        if rel_path in existing_by_source:
                            for old_tbl in existing_by_source[rel_path]["tables"]:
                                conn.execute(f'DROP TABLE IF EXISTS "{old_tbl}"')
                                used_table_names.discard(old_tbl)
                            conn.execute("DELETE FROM _table_catalog WHERE source_file = ?", [rel_path])

                        for sheet_name, df, meta in parsed_sheets:
                            base_name = _make_table_name(
                                file_path.stem, sheet_name, bool(meta.get("single_sheet"))
                            )
                            tbl_name = base_name
                            suffix_idx = 2
                            while tbl_name in used_table_names:
                                tbl_name = f"{base_name}_{suffix_idx}"
                                suffix_idx += 1
                            used_table_names.add(tbl_name)

                            conn.register("_tmp_ingest_df", df)
                            conn.execute(f'CREATE OR REPLACE TABLE "{tbl_name}" AS SELECT * FROM _tmp_ingest_df')
                            conn.unregister("_tmp_ingest_df")

                            col_info = conn.execute(f'DESCRIBE "{tbl_name}"').fetchall()
                            columns_meta = [{"name": c[0], "type": c[1]} for c in col_info]
                            sample_records = json.loads(
                                df.head(5).to_json(orient="records", force_ascii=False, date_format="iso")
                            )

                            conn.execute(
                                """
                                INSERT INTO _table_catalog (
                                    table_name, source_file, sheet_name, file_hash,
                                    row_count, columns_json, sample_json, title_note, updated_at
                                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                                """,
                                [
                                    tbl_name,
                                    rel_path,
                                    sheet_name,
                                    file_hash,
                                    len(df),
                                    json.dumps(columns_meta, ensure_ascii=False),
                                    json.dumps(sample_records, ensure_ascii=False),
                                    str(meta.get("title_note", "")),
                                    int(time.time()),
                                ],
                            )
                        conn.execute("COMMIT")
                    except Exception as exc:
                        try:
                            conn.execute("ROLLBACK")
                        except Exception:
                            pass
                        # 回滚内存侧的表名避让状态，防止同批次后续文件撞名
                        if saved_used_names is not None:
                            used_table_names = saved_used_names
                        logger.warning("tabular_ingest_failed file=%s err=%s", rel_path, exc)
                        failed_files += 1
                        continue

                    commit_file_hash(manifest, rel_path, candidate_entry)
                    updated_files += 1

                deleted_sources = set(existing_by_source.keys()) - current_sources
                for src in deleted_sources:
                    for old_tbl in existing_by_source[src]["tables"]:
                        conn.execute(f'DROP TABLE IF EXISTS "{old_tbl}"')
                    conn.execute("DELETE FROM _table_catalog WHERE source_file = ?", [src])

                total_tables = conn.execute("SELECT COUNT(*) FROM _table_catalog").fetchone()[0]

            prune_manifest(manifest, current_sources)
            save_manifest(manifest_path, manifest)

            return {
                "updated_files": updated_files,
                "skipped_files": skipped_files,
                "deleted_files": len(deleted_sources),
                "failed_files": failed_files,
                "total_tables": int(total_tables),
            }

    def list_tables(self) -> list[dict]:
        with self._lock:
            self._ensure_db_initialized()
            with duckdb.connect(str(self.db_path), read_only=True) as conn:
                rows = conn.execute(
                    """
                    SELECT table_name, source_file, sheet_name, row_count, columns_json, title_note
                    FROM _table_catalog
                    ORDER BY table_name
                    """
                ).fetchall()
        return [
            {
                "source": "local",
                "table_name": r[0],
                "origin": f"{r[1]} (Sheet: {r[2]})",
                "row_count": int(r[3]),
                "columns": json.loads(r[4]),
                "title_note": r[5] or "",
            }
            for r in rows
        ]

    def describe_table(self, table_name: str) -> dict | None:
        with self._lock:
            self._ensure_db_initialized()
            with duckdb.connect(str(self.db_path), read_only=True) as conn:
                row = conn.execute(
                    """
                    SELECT table_name, source_file, sheet_name, row_count, columns_json, sample_json, title_note
                    FROM _table_catalog
                    WHERE lower(table_name) = lower(?)
                    """,
                    [table_name.strip()],
                ).fetchone()
        if not row:
            return None
        return {
            "source": "local",
            "table_name": row[0],
            "origin": f"{row[1]} (Sheet: {row[2]})",
            "row_count": int(row[3]),
            "columns": json.loads(row[4]),
            "samples": json.loads(row[5]),
            "title_note": row[6] or "",
        }

    def build_schema_cards(self) -> list[dict]:
        """为每张表生成紧凑的结构名片文本，写入向量库辅助语义发现。"""
        with self._lock:
            self._ensure_db_initialized()
            with duckdb.connect(str(self.db_path), read_only=True) as conn:
                rows = conn.execute(
                    """
                    SELECT table_name, source_file, sheet_name, file_hash, row_count,
                           columns_json, sample_json, title_note
                    FROM _table_catalog
                    ORDER BY table_name
                    """
                ).fetchall()

        cards: list[dict] = []
        for tbl_name, src, sheet, fhash, row_cnt, cols_json, sample_json, title_note in rows:
            cols = json.loads(cols_json)
            samples = json.loads(sample_json)[:3]
            col_desc = ", ".join(f"{c['name']}({c['type']})" for c in cols)
            sample_lines = "\n".join(json.dumps(s, ensure_ascii=False) for s in samples)
            note_line = f"表格标题备注：{title_note}\n" if title_note else ""
            card_text = (
                f"《数据表：{tbl_name}》· 表结构与字段名片\n"
                f"数据源：local | 来源文件：{src}（Sheet：{sheet}）| 总行数：{row_cnt}\n"
                f"{note_line}"
                f"字段列表：{col_desc}\n"
                f"前几行样例：\n{sample_lines}\n"
                f"提示：如需统计、汇总或筛选该表精确数据，请调用 query_data_table(source=\"local\", sql=\"SELECT ... FROM {tbl_name} ...\")。"
            )
            schema_hash = hashlib.md5(f"{fhash}:{card_text}".encode("utf-8")).hexdigest()
            cards.append({
                "table_name": tbl_name,
                "source_file": src,
                "schema_hash": schema_hash,
                "text": card_text,
            })
        return cards

    def query(self, sql: str, max_rows: int = SQL_MAX_ROWS) -> dict:
        cleaned_sql = validate_readonly_sql(sql, dialect="duckdb")
        with self._lock:
            self._ensure_db_initialized()
            with duckdb.connect(str(self.db_path), read_only=True) as conn:
                # 引擎级兜底：在此只读连接上断开外部访问（文件/扩展/挂载），连接级设置不影响 sync()
                conn.execute("SET enable_external_access = false")
                cursor = conn.execute(cleaned_sql)
                columns = [desc[0] for desc in (cursor.description or [])]
                fetched = cursor.fetchmany(max_rows + 1)

        truncated = len(fetched) > max_rows
        rows = [list(r) for r in fetched[:max_rows]]
        return {
            "source": "local",
            "columns": columns,
            "rows": rows,
            "returned_rows": len(rows),
            "truncated": truncated,
        }

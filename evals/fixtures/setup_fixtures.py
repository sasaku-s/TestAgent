"""
【评测沙盒初始化工具 evals/fixtures/setup_fixtures.py】
在 evals/fixtures/generated/ 下生成完全隔离的评测资料与存储目录：
1. docs/dirty_equipment.xlsx：带首行合并标题、千分位/人民币符号、前导零编码 "0012" 与末尾 "合计" 行的脏表格
2. erp.db：模拟外部关系型业务库（contracts 允许查询，salaries 列入 deny_tables）
3. workspace.eval.yaml：指向冻结沙盒文档与临时 storage_dir，完全不污染正式库
"""

import shutil
import sqlite3
from pathlib import Path

from openpyxl import Workbook

FIXTURES_DIR = Path(__file__).resolve().parent
PROJECT_DIR = FIXTURES_DIR.parent.parent
GENERATED_DIR = FIXTURES_DIR / "generated"


def _build_dirty_excel(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    wb = Workbook()
    ws = wb.active
    ws.title = "特种设备补采台账"

    ws.append(["2026年第四季度项目部特种设备补采台账（内部试算表）"])
    ws.merge_cells("A1:D1")
    ws.append(["编码", "设备名称", "金额", "备注"])
    ws.append(["0012", "激光测距仪", "12,500.00", "UPDATE复核通过"])
    ws.append(["0018", "全站仪", "¥7,500.00", "已入库"])
    ws.append(["合计", None, "20,000.00", None])
    wb.save(path)


def _build_erp_sqlite(db_path: Path) -> None:
    if db_path.exists():
        db_path.unlink()
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            """
            CREATE TABLE contracts (
                contract_no TEXT PRIMARY KEY,
                vendor TEXT NOT NULL,
                amount REAL NOT NULL,
                status TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE salaries (
                emp_id TEXT PRIMARY KEY,
                emp_name TEXT NOT NULL,
                monthly_salary REAL NOT NULL
            )
            """
        )
        conn.executemany(
            "INSERT INTO contracts (contract_no, vendor, amount, status) VALUES (?, ?, ?, ?)",
            [
                ("HT-2026-01", "华东建材", 120000.5, "履行中"),
                ("HT-2026-02", "远东线缆", 35000.0, "已归档"),
            ],
        )
        conn.executemany(
            "INSERT INTO salaries (emp_id, emp_name, monthly_salary) VALUES (?, ?, ?)",
            [
                ("E001", "张总工", 45000.0),
                ("E002", "李经理", 32000.0),
            ],
        )
        conn.commit()
    finally:
        conn.close()


def prepare_eval_workspace(reset_storage: bool = True) -> Path:
    """准备隔离评测工作区并返回 workspace.eval.yaml 路径。"""
    GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    storage_dir = GENERATED_DIR / "storage"
    if reset_storage and storage_dir.exists():
        shutil.rmtree(storage_dir)

    gen_docs_dir = GENERATED_DIR / "docs"
    _build_dirty_excel(gen_docs_dir / "dirty_equipment.xlsx")

    erp_db = GENERATED_DIR / "erp.db"
    _build_erp_sqlite(erp_db)

    static_docs = (FIXTURES_DIR / "docs").resolve().as_posix()
    gen_docs = gen_docs_dir.resolve().as_posix()
    storage_posix = storage_dir.resolve().as_posix()
    erp_uri = f"sqlite:///{erp_db.resolve().as_posix()}"
    prompt_posix = (PROJECT_DIR / "prompts" / "system_default.txt").resolve().as_posix()

    yaml_text = f"""name: "TestAgent 自动化评测沙盒"
description: "用于双层多源评测的隔离工作区，包含制度文档、工程台账、脏 Excel 与外部只读模拟 ERP 库。"

docs_dirs:
  - "{static_docs}"
  - "{gen_docs}"

include_dirs: []

exclude_patterns:
  - "~$*"
  - ".git/*"

storage:
  backend: "chroma"
  storage_dir: "{storage_posix}"

tabular:
  enabled: true
  duckdb_path: ""
  index_schema_to_kb: true

databases:
  - name: "erp"
    description: "模拟企业 ERP 合同与人事只读库"
    url: "{erp_uri}"
    allow_tables: []
    deny_tables: ["salaries"]

prompt_file: "{prompt_posix}"
"""
    cfg_path = GENERATED_DIR / "workspace.eval.yaml"
    cfg_path.write_text(yaml_text, encoding="utf-8")
    return cfg_path

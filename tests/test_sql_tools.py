"""
【SQL 工具链路步数减负单元测试 tests/test_sql_tools.py】
覆盖：
1. describe_table 批量探查：table_names 列表、逗号分隔 table_name 兼容写法、单次上限 5 张；
2. 表级 ACL 隔离：禁用表绝不返回任何列/行信息，逐表独立校验；
3. 单表 describe_table 语义保持不变（PermissionError / ValueError）；
4. list_data_tables 字段类型展示与窄命中兜底提示；
5. DataQueryManager.describe_tables 批量接口。

运行方式：
    python -m unittest tests.test_sql_tools -v
"""

import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from core.tabular import DataQueryManager
from tools.sql import _parse_table_names, describe_table, list_data_tables


class _StubTableStore:
    """本地表格引擎桩：仅用于隔离测试外部库链路。"""

    def list_tables(self):
        return []

    def describe_table(self, table_name):
        return None

    def query(self, sql, max_rows=50):
        return {}


def _build_external_db(db_path: str) -> DataQueryManager:
    ext_cfgs = [{
        "name": "erpp",
        "description": "测试业务库（只读）",
        "url": f"sqlite:///{db_path}",
        "allow_tables": set(),
        "deny_tables": {"salaries"},
    }]
    return DataQueryManager(table_store=_StubTableStore(), external_dbs=ext_cfgs)


class TestDescribeTableBatch(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        db_path = str(Path(self.tmp.name) / "erp.db")
        conn = sqlite3.connect(db_path)
        conn.execute("CREATE TABLE contracts (id INTEGER, contract_no TEXT, amount REAL)")
        conn.execute("INSERT INTO contracts VALUES (1, 'HT001', 100.5)")
        conn.execute("CREATE TABLE salaries (emp_id INTEGER, monthly_salary REAL)")
        conn.execute("INSERT INTO salaries VALUES (1, 9999.0)")
        conn.commit()
        conn.close()
        self.manager = _build_external_db(db_path)
        self._patcher = patch("tools.sql.get_data_manager", return_value=self.manager)
        self._patcher.start()

    def tearDown(self):
        self._patcher.stop()
        self.tmp.cleanup()

    def test_single_table_compat(self):
        """单表调用保持原语义不变。"""
        info = self.manager.describe_table(source="erpp", table_name="contracts")
        self.assertEqual(info["table_name"], "contracts")
        self.assertEqual([c["name"] for c in info["columns"]], ["id", "contract_no", "amount"])
        self.assertEqual(info["row_count"], 1)

    def test_single_table_denied_raises_permission(self):
        with self.assertRaises(PermissionError):
            self.manager.describe_table(source="erpp", table_name="salaries")

    def test_batch_via_table_names(self):
        out = describe_table.invoke({
            "source": "erpp",
            "table_names": ["contracts", "salaries"],
        })
        self.assertIn("`contracts`", out)
        self.assertIn("INTEGER", out)
        self.assertIn("salaries", out)
        self.assertIn("无权访问", out)
        # 禁用表绝不泄露任何列名或行数据
        self.assertNotIn("monthly_salary", out)
        self.assertNotIn("9999", out)

    def test_batch_via_comma_separated_table_name(self):
        out = describe_table.invoke({"source": "erpp", "table_name": "contracts, salaries"})
        self.assertIn("`contracts`", out)
        self.assertIn("无权访问", out)

    def test_batch_more_than_five_rejected(self):
        names = ", ".join(f"table{i}" for i in range(6))
        out = describe_table.invoke({"source": "erpp", "table_name": names})
        self.assertIn("最多批量查看 5 张表", out)

    def test_batch_manager_method_captures_errors(self):
        results = self.manager.describe_tables("erpp", ["contracts", "salaries", "missing"])
        self.assertEqual(len(results), 3)
        self.assertIn("info", results[0])
        self.assertIn("error", results[1])
        self.assertIn("无权访问", results[1]["error"])
        self.assertIn("error", results[2])

    def test_parse_table_names(self):
        self.assertEqual(_parse_table_names("A", ["B"]), ["B", "A"])
        self.assertEqual(_parse_table_names("A, B , A"), ["A", "B"])
        self.assertEqual(_parse_table_names("", None), [])
        self.assertEqual(_parse_table_names("  "), [])


class TestListDataTables(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        db_path = str(Path(self.tmp.name) / "erp.db")
        conn = sqlite3.connect(db_path)
        conn.execute("CREATE TABLE contracts (contract_no TEXT, amount REAL)")
        conn.execute("CREATE TABLE employees (emp_name TEXT, age INTEGER)")
        conn.execute("CREATE TABLE goods (sku TEXT, price REAL)")
        conn.commit()
        conn.close()
        self.manager = _build_external_db(db_path)
        self._patcher = patch("tools.sql.get_data_manager", return_value=self.manager)
        self._patcher.start()

    def tearDown(self):
        self._patcher.stop()
        self.tmp.cleanup()

    def test_shows_column_types(self):
        out = list_data_tables.invoke({"source": "erpp", "keyword": ""})
        self.assertIn("contract_no(TEXT)", out)
        self.assertIn("amount(REAL)", out)

    def test_narrow_hit_hint_appended(self):
        out = list_data_tables.invoke({"source": "erpp", "keyword": "contract"})
        self.assertIn("`contracts`", out)
        self.assertIn("同源其余可用表", out)
        self.assertIn("employees", out)
        self.assertIn("table_names", out)

    def test_full_listing_no_hint(self):
        out = list_data_tables.invoke({"source": "erpp", "keyword": ""})
        self.assertNotIn("同源其余可用表", out)

    def test_keyword_miss_lists_all_tables(self):
        out = list_data_tables.invoke({"source": "erpp", "keyword": "不存在的东西"})
        self.assertIn("未找到包含关键词", out)
        self.assertIn("`contracts`", out)

    def test_denied_table_hidden(self):
        """ACL 禁用表不出现在表清单中，也不进入兜底提示。"""
        out = list_data_tables.invoke({"source": "erpp", "keyword": ""})
        self.assertNotIn("salaries", out)


if __name__ == "__main__":
    unittest.main()

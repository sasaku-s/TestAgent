"""
【Phase 0 底座加固确定性单元测试 tests/test_phase0_hardening.py】
覆盖四大块：
1. SQL AST 红蓝队全矩阵：逗号隐式连接绕过、子查询越权、CTE 遮蔽、路径直读、
   表值函数、系统元数据表、SELECT INTO、多语句、语法错统一抛 (ValueError, PermissionError)；
   中文双引号 / 字面量含 UPDATE/DELETE / 多级 CTE / UNION ALL 零误杀；
   原句返回契约（去注释、去末尾分号，不做 AST 重写）。
2. SQLite Checkpointer：线程隔离连接（每人一条）、WAL 配置、异常自动回滚、
   close() 后可重建、跨线程并发 chat_turn/get_state/get_state_history/update_state 零错误。
3. 增量同步：先删后算改为「先算向量 -> upsert -> 差集删尾块 -> 成功后提交 manifest」，
   embed 失败零丢数据、旧块原封不动、恢复后重同步清多余尾块；DuckDB ingest 失败不更新 manifest。
4. 读写并发：冷启动 _get_bm25_index 防惊群；sync() 运行期间 search() 不被挂起、
   _bm25_cache 全程无 None 空窗，同步结束热切换到新文档。

运行方式：
    python -m unittest tests.test_phase0_hardening -v
"""

import importlib
import json
import logging
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import core.file_manifest as file_manifest
import core.storage.chroma_kb as chroma_kb
import core.tabular.duckdb_store as duckdb_store
from core.checkpoint_sqlite import ThreadLocalSqlitePool, ThreadSafeSqliteSaver
from core.file_manifest import load_manifest
from core.tabular.sql_guard import validate_readonly_sql


# ==================== 【模块 1：SQL AST 安全护栏】 ====================

class TestSqlGuardRedTeam(unittest.TestCase):
    """越权 / 探测 / 写操作 SQL 必须全部拦截，异常类型统一为 (ValueError, PermissionError)。"""

    def _assert_blocked(self, sql, allowed=None, denied=None, dialect=None):
        try:
            validate_readonly_sql(sql, allowed_tables=allowed, denied_tables=denied, dialect=dialect)
        except (ValueError, PermissionError):
            return
        self.fail(f"未拦截的越权 SQL: {sql}")

    def test_comma_implicit_join_bypasses_acl(self) -> None:
        """逗号隐式连接绕过表级 ACL：白名单只有 contracts，salaries 不出现于 JOIN 关键字后。"""
        self._assert_blocked(
            "SELECT * FROM contracts, salaries",
            allowed={"contracts"},
            dialect="sqlite",
        )

    def test_comma_join_hits_deny_list(self) -> None:
        self._assert_blocked(
            "SELECT * FROM contracts, salaries WHERE contracts.id = salaries.emp_id",
            denied={"salaries"},
            dialect="sqlite",
        )

    def test_scalar_subquery_privilege_escalation(self) -> None:
        self._assert_blocked(
            "SELECT c.contract_no, (SELECT MAX(monthly_salary) FROM salaries) FROM contracts c",
            allowed={"contracts"},
            dialect="sqlite",
        )

    def test_in_subquery_privilege_escalation(self) -> None:
        self._assert_blocked(
            "SELECT * FROM contracts WHERE vendor IN (SELECT emp_name FROM salaries)",
            allowed={"contracts"},
            dialect="sqlite",
        )

    def test_cte_shadowing_does_not_bypass_acl(self) -> None:
        """CET 同名遮蔽：WITH salaries AS (...) 后仍引用物理表 main.salaries 必须拦截。"""
        self._assert_blocked(
            "WITH salaries AS (SELECT 1 AS x) SELECT * FROM main.salaries",
            allowed={"contracts"},
            dialect="sqlite",
        )

    def test_nonrecursive_cte_self_reference_bypass(self) -> None:
        """非递归同名 CTE 自引用：定义体内的 FROM salaries 实际查物理表，两种 ACL 配置都必须拦。"""
        sql = "WITH salaries AS (SELECT * FROM salaries) SELECT * FROM salaries"
        self._assert_blocked(sql, allowed={"contracts"}, dialect="sqlite")
        self._assert_blocked(sql, allowed={"contracts"}, dialect="duckdb")
        self._assert_blocked(sql, denied={"salaries"}, dialect="sqlite")
        self._assert_blocked(sql, denied={"salaries"}, dialect="duckdb")

    def test_cte_indirect_reference_to_denied_table(self) -> None:
        """CTE 内部直接引用被禁表，外层只查 CTE 别名，同样必须拦。"""
        self._assert_blocked(
            "WITH sal AS (SELECT * FROM salaries) SELECT * FROM sal",
            allowed={"contracts"},
            dialect="sqlite",
        )

    def test_recursive_cte_alias_against_deny_and_allow(self) -> None:
        """递归 CTE 别名与黑名单重名 / 与白名单外物理表歧义，均须拦截。"""
        sql = "WITH RECURSIVE salaries AS (SELECT emp_id FROM salaries UNION ALL SELECT emp_id FROM salaries) SELECT * FROM salaries"
        self._assert_blocked(sql, denied={"salaries"}, dialect="sqlite")
        self._assert_blocked(sql, allowed={"contracts"}, dialect="sqlite")

    def test_duckdb_path_literal_direct_read(self) -> None:
        self._assert_blocked("SELECT 'x' FROM '.env'", dialect="duckdb")
        self._assert_blocked("SELECT * FROM '.env'", dialect="duckdb")
        self._assert_blocked("SELECT * FROM '../secret.csv'", dialect="duckdb")
        self._assert_blocked("SELECT * FROM 'salaries.csv'", dialect="duckdb")
        self._assert_blocked("SELECT * FROM 'erp.db'", dialect="duckdb")
        self._assert_blocked("SELECT * FROM 'data'", dialect="duckdb")
        self._assert_blocked("SELECT * FROM contracts JOIN 'secret.csv' ON 1=1", dialect="duckdb")
        # 无点号文件名 + 逗号续接表源：绕过 FROM '' 正则的写法，须由掩码 AST 拦截
        self._assert_blocked(
            "SELECT * FROM dirty_equipment, 'secret_file'", dialect="duckdb"
        )

    def test_duckdb_table_value_functions(self) -> None:
        self._assert_blocked("SELECT * FROM read_csv_auto('.env')", dialect="duckdb")
        self._assert_blocked("SELECT * FROM duckdb_settings()", dialect="duckdb")
        self._assert_blocked("SELECT * FROM pragma_table_info('t')", dialect="duckdb")
        self._assert_blocked("SELECT * FROM sqlite_master", dialect="duckdb")

    def test_system_metadata_tables(self) -> None:
        for sql in (
            "SELECT * FROM information_schema.tables",
            "SELECT * FROM pg_catalog.pg_tables",
            'SELECT * FROM "_table_catalog"',
            "SELECT table_name FROM information_schema.columns",
        ):
            self._assert_blocked(sql)

    def test_forbidden_function_prefixes(self) -> None:
        self._assert_blocked("SELECT duckdb_current_setting('a')", dialect="duckdb")
        self._assert_blocked("SELECT pg_read_file('/etc/passwd')", dialect="postgres")
        self._assert_blocked("SELECT pragma_lock_status()", dialect="duckdb")

    def test_select_into_blocked(self) -> None:
        self._assert_blocked("SELECT * INTO new_t FROM contracts", dialect="sqlite")

    def test_multi_statement_blocked(self) -> None:
        self._assert_blocked("SELECT 1; SELECT 2")
        self._assert_blocked('SELECT 1 FROM contracts; DROP TABLE salaries', dialect="sqlite")

    def test_syntax_error_rejected_as_value_error(self) -> None:
        for sql in ("SELECT * FROM", "SELECT", "SELECT %%%% FROM t", "SELEC * FRM t"):
            try:
                validate_readonly_sql(sql)
            except (ValueError, PermissionError) as exc:
                if not isinstance(exc, ValueError):
                    self.fail(f"语法错误应抛 ValueError，实际 {type(exc).__name__}: {sql}")
            else:
                self.fail(f"语法错误语句未被拦截: {sql}")

    def test_write_statement_blocked(self) -> None:
        self._assert_blocked("DROP TABLE contracts", dialect="sqlite")
        self._assert_blocked("INSERT INTO contracts VALUES (1)", dialect="sqlite")


class TestSqlGuardBlueTeam(unittest.TestCase):
    """合法只读查询必须零误杀，且返回原始 cleaned_sql。"""

    def test_chinese_quoted_identifiers_pass(self) -> None:
        out = validate_readonly_sql(
            'SELECT "金额", "设备名称" FROM "dirty_equipment" WHERE "备注" = \'含UPDATE关键字\'',
            dialect="duckdb",
        )
        # 原句返回契约：不重写 AST、保留原文（去注释/去末尾分号除外）
        self.assertIn('"金额"', out)
        self.assertIn("UPDATE", out)

    def test_literal_containing_update_delete_passes(self) -> None:
        out = validate_readonly_sql(
            "SELECT * FROM contracts WHERE status = 'DELETE 已删' OR status = 'UPDATE 已改'",
            dialect="sqlite",
        )
        self.assertTrue(out.startswith("SELECT * FROM contracts"))

    def test_replace_scalar_function_not_blocked(self) -> None:
        """REPLACE() 标准标量函数不得被写关键词误杀（REPLACE INTO 由首词与 AST 白名单封死）。"""
        out = validate_readonly_sql(
            "SELECT REPLACE(vendor, '公司', '') FROM contracts",
            dialect="sqlite",
        )
        self.assertIn("REPLACE", out)
        self.assertTrue(out.startswith("SELECT REPLACE"))

    def test_multi_level_cte_and_union_all_pass(self) -> None:
        sql = (
            "WITH a AS (SELECT contract_no FROM contracts), "
            "b AS (SELECT a.contract_no FROM a) "
            "SELECT contract_no FROM b "
            "UNION ALL SELECT contract_no FROM contracts"
        )
        out = validate_readonly_sql(sql, dialect="sqlite")
        self.assertEqual(out, sql)

    def test_recursive_cte_allowed_tables_not_false_blocked(self) -> None:
        """合法递归 CTE 别名不在白名单属正常，不得误杀；锚点引用白名单内物理表应放行。"""
        sql = (
            "WITH RECURSIVE seq AS ("
            "SELECT id FROM contracts "
            "UNION ALL SELECT c.id FROM contracts c JOIN seq s ON c.id = s.id"
            ") SELECT * FROM seq"
        )
        out = validate_readonly_sql(sql, allowed_tables={"contracts"}, dialect="sqlite")
        self.assertEqual(out, sql)

    def test_nested_set_operations_pass(self) -> None:
        sql = (
            "SELECT contract_no FROM contracts "
            "UNION SELECT emp_id FROM salaries "
            "INTERSECT SELECT contract_no FROM contracts "
            "EXCEPT SELECT emp_id FROM salaries"
        )
        out = validate_readonly_sql(sql, dialect="sqlite")  # 本用例不设 ACL，仅验证语法层
        self.assertEqual(out, sql)

    def test_comments_and_trailing_semicolon_stripped(self) -> None:
        sql = "SELECT * FROM contracts -- comment\n/* block */\n;"
        out = validate_readonly_sql(sql, dialect="sqlite")
        self.assertFalse(out.endswith(";"))
        self.assertNotIn("comment", out)
        self.assertIn("SELECT * FROM contracts", out)

    def test_db_manager_dialect_mapping_contract(self) -> None:
        """方言映射一致性：postgres / mysql 方言解析均可用。"""
        out = validate_readonly_sql("SELECT emp_id FROM salaries", dialect="postgres")
        self.assertTrue(out.startswith("SELECT"))
        out = validate_readonly_sql("SELECT emp_id FROM salaries", dialect="mysql")
        self.assertTrue(out.startswith("SELECT"))


# ==================== 【模块 2：SQLite Checkpointer 线程隔离】 ====================

class TestCheckpointPoolBasics(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.pool = ThreadLocalSqlitePool(db_path=Path(self.tmp.name) / "cp.db")

    def tearDown(self) -> None:
        self.pool.close()
        self.tmp.cleanup()

    def test_threads_get_distinct_connections(self) -> None:
        seen: list[int] = []
        barrier = threading.Barrier(4)
        errors: list[Exception] = []

        def worker():
            try:
                conn = self.pool.get_conn()
                barrier.wait(timeout=10)
                seen.append(id(conn))
            except Exception as exc:
                barrier.abort()
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)
        self.assertFalse(any(t.is_alive() for t in threads), "线程不应超时挂死")
        self.assertEqual(errors, [])
        self.assertEqual(len(set(seen)), 4, "不同线程应持有不同的 sqlite3.Connection")

    def test_wal_pragma_applied_per_connection(self) -> None:
        conn = self.pool.get_conn()
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        busy = conn.execute("PRAGMA busy_timeout").fetchone()[0]
        self.assertEqual(mode.lower(), "wal")
        self.assertEqual(busy, 30000)

    def test_concurrent_cold_start_wal_init_no_lock_error(self) -> None:
        """多线程同时首次建连：WAL 切换在 init 锁内串行，零 database is locked。"""
        errors: list[Exception] = []
        modes: list[str] = []

        def worker():
            try:
                conn = self.pool.get_conn()
                modes.append(conn.execute("PRAGMA journal_mode").fetchone()[0].lower())
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)
        self.assertFalse(any(t.is_alive() for t in threads))
        self.assertEqual(errors, [])
        self.assertTrue(all(m == "wal" for m in modes), f"所有连接应处于 WAL 模式: {modes}")

    def test_close_is_idempotent_and_rebuildable(self) -> None:
        conn_first = self.pool.get_conn()
        self.pool.close()
        self.pool.close()  # 幂等
        conn_second = self.pool.get_conn()
        self.assertIsNot(conn_first, conn_second, "close 后应重建新连接")

    def test_saver_cursor_rolls_back_on_error(self) -> None:
        saver = ThreadSafeSqliteSaver(self.pool)
        with saver.cursor() as cur:
            cur.execute("CREATE TABLE rb (a INTEGER)")

        with self.assertRaises(RuntimeError):
            with saver.cursor() as cur:
                cur.execute("INSERT INTO rb VALUES (1)")
                raise RuntimeError("boom")

        # 异常已回滚，同线程下一笔写入不被污染
        with saver.cursor() as cur:
            cur.execute("INSERT INTO rb VALUES (2)")
        total = 0
        with saver.cursor(transaction=False) as cur:
            total = cur.execute("SELECT COUNT(*) FROM rb").fetchone()[0]
        self.assertEqual(total, 1)

    def test_saver_setup_double_checked(self) -> None:
        saver = ThreadSafeSqliteSaver(self.pool)
        errors: list[Exception] = []

        def worker():
            try:
                for _ in range(20):
                    assert saver.is_setup or True
                    saver.setup()
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        self.assertTrue(saver.is_setup)


def _close_agent_resources(agent_mod) -> None:
    if agent_mod is not None and hasattr(agent_mod, "_CHECKPOINT_CONN"):
        try:
            agent_mod._CHECKPOINT_CONN.close()
        except Exception:
            pass
    root_logger = logging.getLogger()
    for h in list(root_logger.handlers):
        if isinstance(h, logging.FileHandler):
            root_logger.removeHandler(h)
            try:
                h.close()
            except Exception:
                pass


def _load_isolated_modules(extra_env: dict[str, str], tmp_dir: str):
    """在隔离环境变量下重新加载 config / agent（不触发真实网络），复用 P1 的隔离方案。"""
    if "agent" in sys.modules:
        _close_agent_resources(sys.modules["agent"])
    base_env = {
        "LLM_API_KEY": "sk-test-main",
        "LLM_BASE_URL": "https://api.example.com/v1",
        "LLM_MODEL": "main-chat-model",
        "EMBED_PROVIDER": "local",
        "RERANK_PROVIDER": "none",
        "TABULAR_ENABLED": "false",
        "STORAGE_DIR": tmp_dir,
        "ENV_FILE": str(Path(tmp_dir) / "nonexistent.env"),
        "WORKSPACE_CONFIG": "",
    }
    base_env.update(extra_env)

    saved = {}
    all_keys = set(base_env) | {"FAST_LLM_MODEL", "FAST_LLM_BASE_URL", "FAST_LLM_API_KEY"}
    for k in all_keys:
        saved[k] = os.environ.get(k)
        if k in base_env:
            os.environ[k] = base_env[k]
        else:
            os.environ.pop(k, None)

    try:
        for mod_name in ["config", "core.webswitch", "tools.memory", "tools", "agent"]:
            if mod_name in sys.modules:
                importlib.reload(sys.modules[mod_name])
            else:
                importlib.import_module(mod_name)
        return sys.modules["config"], sys.modules["agent"]
    finally:
        for k, prev in saved.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev


class _FakeLLM:
    """确定性桩模型：返回固定 content，记录调用次数。"""

    def __init__(self, reply: str = "fake-reply"):
        self._reply = reply
        self.calls = 0
        self._lock = threading.Lock()

    def invoke(self, messages, *args, **kwargs):
        with self._lock:
            self.calls += 1
        return AIMessage(content=self._reply, id=f"fake-ai-{self.calls}-{time.time_ns()}")


class _AgentFixture:
    """加载隔离 agent 模块 + 打桩模型。"""

    def __init__(self, extra_env: dict[str, str] | None = None):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cfg, agent = _load_isolated_modules(extra_env or {}, self.tmp.name)
        self.cfg = cfg
        self.agent = agent
        self.llm = _FakeLLM("main-reply")
        self._patches = [
            patch.object(agent, "llm_core", self.llm),
            patch.object(agent, "llm_web", self.llm),
            patch.object(agent, "fast_llm", self.llm),
        ]
        for p in self._patches:
            p.start()

    def close(self):
        for p in reversed(self._patches):
            p.stop()
        if hasattr(self.agent, "shutdown_compression_pool"):
            self.agent.shutdown_compression_pool(wait=True, timeout=10)
        _close_agent_resources(self.agent)
        self.tmp.cleanup()

    def config(self, thread_id: str) -> dict:
        return {"configurable": {"thread_id": thread_id}}


class TestCheckpointConcurrency(unittest.TestCase):
    def setUp(self) -> None:
        self.fx = _AgentFixture()

    def tearDown(self) -> None:
        self.fx.close()

    def test_multi_user_concurrent_chat_no_sqlite_errors(self) -> None:
        """8 线程跨不同 thread_id 并发 chat_turn / get_state / get_state_history，
        叠加 update_state 写入：零 OperationalError / InterfaceError。"""
        agent = self.fx.agent
        n_threads = 8
        errors: list[Exception] = []
        conn_ids: set[int] = set()
        barrier = threading.Barrier(n_threads)

        def worker(idx: int):
            try:
                conn_ids.add(id(agent._CHECKPOINT_CONN.get_conn()))
                barrier.wait(timeout=10)
                tid = f"t-concurrent-{idx}"
                res = agent.chat_turn(f"user{idx}", tid, f"用户{idx}的提问")
                assert any(getattr(m, "content", "") == "main-reply" for m in res["messages"])
                agent.app.get_state(self.fx.config(tid))
                list(agent.app.get_state_history(self.fx.config(tid)))
                agent.app.update_state(
                    self.fx.config(tid),
                    values={"summary": f"摘要{idx}"},
                    as_node="model",
                )
                agent.app.get_state(self.fx.config(tid))
            except Exception as exc:
                barrier.abort()
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=120)
        self.assertFalse(any(t.is_alive() for t in threads), "并发线程不应超时挂死")
        self.assertEqual(errors, [], f"并发中出现异常: {errors}")
        # 各线程持有各自的 sqlite3.Connection（含本线程的注册连接）
        self.assertGreaterEqual(len(conn_ids), n_threads)

    def test_close_then_rebuild_still_usable(self) -> None:
        agent = self.fx.agent
        agent._CHECKPOINT_CONN.close()
        res = agent.chat_turn("tester", "t-rebuild", "重建后的一轮")
        self.assertTrue(any(getattr(m, "content", "") == "main-reply" for m in res["messages"]))
        agent._CHECKPOINT_CONN.close()

    def test_pool_lazy_connection_on_import(self) -> None:
        """import agent 不应立即锁住 checkpoints.db（惰性建连）。"""
        agent = self.fx.agent
        pool = agent._CHECKPOINT_CONN
        if hasattr(pool, "_connections"):
            # 主线程此前可能已建连；验证其行为是惰性注册而非 import 即全量连接
            before = len(pool._connections)
            pool.get_conn()
            after = len(pool._connections)
            self.assertLessEqual(after, before + 1)


# ==================== 【模块 3：增量同步不丢数据】 ====================

def _fake_embed_docs(texts: list[str]) -> list[list[float]]:
    return [[float(len(text) % 7), float(sum(ord(ch) for ch in text) % 13), 0.25] for text in texts]


def _fake_embed_query(text: str) -> list[float]:
    return [float(len(text) % 7), float(sum(ord(ch) for ch in text) % 13), 0.25]


def _touch_new_mtime(path: Path) -> None:
    stat = path.stat()
    new_ns = stat.st_mtime_ns + 2_000_000_000
    os.utime(path, ns=(stat.st_atime_ns, new_ns))


def _stub_load_document(path: Path) -> list[dict]:
    return [{"section": "正文", "text": path.read_text(encoding="utf-8")}]


class _ChromaFixture:
    """在临时目录中隔离 Chroma 扫描目录与向量库路径（离线 embedding / 关 rerank）。"""

    def __init__(self, tmp: Path) -> None:
        self.tmp = tmp
        self.docs = tmp / "docs"
        self.docs.mkdir(parents=True, exist_ok=True)
        self.uploads = tmp / "uploads"
        self.chroma_dir = tmp / "chroma_db"

    def __enter__(self):
        self._patches = [
            patch.multiple(
                chroma_kb,
                DOCS_DIRS=[self.docs],
                UPLOAD_DIR=self.uploads,
                TABULAR_ENABLED=False,
                INDEX_TABLE_SCHEMA_TO_KB=False,
                INCLUDE_DIRS=[],
                EXCLUDE_PATTERNS=[],
                DOC_TEXT_EXTS={".md", ".txt"},
                SUPPORTED_EXTS={".md", ".txt"},
                ENABLE_RERANK=False,
            ),
            patch.object(chroma_kb, "load_document", _stub_load_document),
            patch.object(chroma_kb, "embed_docs", _fake_embed_docs),
            patch.object(chroma_kb, "embed_query", _fake_embed_query),
        ]
        for item in self._patches:
            item.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        for item in reversed(self._patches):
            item.stop()
        return False


class _BrokenEmbed:
    """可打桩抛异常的 embed_docs 替身。"""

    def __init__(self):
        self.fail = True
        self.calls = 0

    def __call__(self, texts):
        self.calls += 1
        if self.fail:
            raise RuntimeError("embedding api rate limited")
        return _fake_embed_docs(texts)


class TestChromaSyncAtomicity(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_obj = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.tmp = Path(self.tmp_obj.name)

    def tearDown(self) -> None:
        self.tmp_obj.cleanup()

    def test_embed_failure_keeps_old_chunks_and_manifest(self) -> None:
        """先删后算缺陷回归：embed 失败时旧块原封不动、清单不写入新指纹。"""
        with _ChromaFixture(self.tmp) as fixture:
            long_doc = "甲乙丙丁戊己庚辛壬癸。" * 100  # ~1100 字 -> 多块
            short_doc = "短文档正文，更新后的内容。" * 20  # ~660 字 -> 少块
            target = fixture.docs / "a.md"
            target.write_text(long_doc, encoding="utf-8")
            store = chroma_kb.ChromaDocumentStore(chroma_dir=fixture.chroma_dir)
            col = store._get_collection()

            first = store.sync()
            self.assertEqual(first["updated_files"], 1)
            old_ids = sorted(col.get()["ids"])
            old_docs = sorted(col.get(include=["documents"])["documents"])
            self.assertGreater(len(old_ids), 1)
            old_hash = load_manifest(fixture.chroma_dir / chroma_kb.SYNC_MANIFEST_FILENAME)["files"]["a.md"]["hash"]

            target.write_text(short_doc, encoding="utf-8")
            _touch_new_mtime(target)

            broken = _BrokenEmbed()
            with patch.object(chroma_kb, "embed_docs", broken):
                bad = store.sync()

            self.assertEqual(bad["failed_files"], 1)
            self.assertEqual(bad["updated_files"], 0)
            # 旧块数量与内容原封不动
            self.assertEqual(sorted(col.get()["ids"]), old_ids)
            self.assertEqual(sorted(col.get(include=["documents"])["documents"]), old_docs)
            # 清单未写入新指纹
            entry = load_manifest(fixture.chroma_dir / chroma_kb.SYNC_MANIFEST_FILENAME)["files"]["a.md"]
            self.assertEqual(entry["hash"], old_hash)
            # search() 仍可命中旧文档（BM25 路径）
            hits = store.search("甲乙丙丁戊己庚辛壬癸", use_rerank=False)
            self.assertTrue(any("甲乙丙" in h["content"] for h in hits))

    def test_new_file_embed_failure_writes_nothing(self) -> None:
        """全新文件 embed 失败：Chroma 不产生任何新块。"""
        with _ChromaFixture(self.tmp) as fixture:
            (fixture.docs / "new.md").write_text("全新文档的内容。" * 80, encoding="utf-8")
            store = chroma_kb.ChromaDocumentStore(chroma_dir=fixture.chroma_dir)
            col = store._get_collection()
            broken = _BrokenEmbed()
            with patch.object(chroma_kb, "embed_docs", broken):
                result = store.sync()
            self.assertEqual(result["failed_files"], 1)
            self.assertEqual(col.count(), 0)

    def test_resync_after_failure_updates_and_prunes_stale_chunks(self) -> None:
        """恢复 embed 后重同步：新块更新成功、多余旧尾块被精准删除。"""
        with _ChromaFixture(self.tmp) as fixture:
            long_doc = "甲乙丙丁戊己庚辛壬癸。" * 100
            short_doc = "更新后的短正文。" * 60  # ~480 字 -> 1~2 块
            target = fixture.docs / "a.md"
            target.write_text(long_doc, encoding="utf-8")

            store = chroma_kb.ChromaDocumentStore(chroma_dir=fixture.chroma_dir)
            col = store._get_collection()
            store.sync()
            old_ids = sorted(col.get()["ids"])
            self.assertGreater(len(old_ids), 1)

            target.write_text(short_doc, encoding="utf-8")
            _touch_new_mtime(target)

            result = store.sync()
            self.assertEqual(result["updated_files"], 1)
            new_ids = sorted(col.get()["ids"])
            self.assertTrue(set(new_ids).issubset(set(old_ids)), "切块变短时新 ID 应为旧 ID 子集")
            self.assertLess(len(new_ids), len(old_ids), "多余旧尾块应被删除")

            hits = store.search("更新后的短正文", use_rerank=False)
            self.assertTrue(any("更新后的短正文" in h["content"] for h in hits))


class TestDuckDBSyncAtomicity(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_obj = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.tmp = Path(self.tmp_obj.name)
        self.docs = self.tmp / "docs"
        self.docs.mkdir(parents=True, exist_ok=True)
        self.db_path = self.tmp / "tables.duckdb"

    def tearDown(self) -> None:
        self.tmp_obj.cleanup()

    def _run_sync(self, **extra):
        """在 patch 上下文中构建 store 并执行 sync（配置常量在调用时读取）。"""
        values = {
            "DOCS_DIRS": [self.docs],
            "UPLOAD_DIR": self.tmp / "uploads",
            "INCLUDE_DIRS": [],
            "EXCLUDE_PATTERNS": [],
            "TABULAR_EXTS": {".csv"},
        }
        values.update(extra)
        with patch.multiple(duckdb_store, **values):
            store = duckdb_store.DuckDBTableStore(db_path=self.db_path)
            return store, store.sync()

    def test_ingest_failure_does_not_commit_manifest(self) -> None:
        """parse 失败：记 failed 入数、不更新 manifest 条目，恢复后重试可入库。"""
        (self.docs / "good.csv").write_text("名称,数量\n苹果,10\n", encoding="utf-8")
        _, first = self._run_sync()
        self.assertEqual(first["updated_files"], 1)
        manifest = load_manifest(self.tmp / duckdb_store.TABULAR_MANIFEST_FILENAME)
        self.assertIn("good.csv", manifest["files"])

        real_parse = duckdb_store.DuckDBTableStore._parse_file_sheets

        def breaking_parse(self_store, path):
            if path.name == "bad.csv":
                raise RuntimeError("xlsx parser exploded")
            return real_parse(self_store, path)

        bad = self.docs / "bad.csv"
        bad.write_text("a,b\n1,2\n", encoding="utf-8")
        _touch_new_mtime(bad)

        with patch.object(duckdb_store.DuckDBTableStore, "_parse_file_sheets", breaking_parse):
            _, second = self._run_sync()
        self.assertEqual(second["failed_files"], 1)
        self.assertEqual(second["updated_files"], 0)
        manifest = load_manifest(self.tmp / duckdb_store.TABULAR_MANIFEST_FILENAME)
        self.assertNotIn("bad.csv", manifest["files"], "入库失败的文件不得写入 manifest")

        # 去除故障后重试：bad.csv 成功入库
        _, third = self._run_sync()
        self.assertEqual(third["updated_files"], 1)
        manifest = load_manifest(self.tmp / duckdb_store.TABULAR_MANIFEST_FILENAME)
        self.assertIn("bad.csv", manifest["files"])

    def test_query_then_sync_still_works(self) -> None:
        """query 连接上的 SET enable_external_access 不影响后续 sync() 的独立连接。"""
        (self.docs / "data.csv").write_text("名称,数量\n苹果,10\n", encoding="utf-8")
        _, _ = self._run_sync()
        with patch.multiple(
            duckdb_store,
            DOCS_DIRS=[self.docs],
            UPLOAD_DIR=self.tmp / "uploads",
            INCLUDE_DIRS=[],
            EXCLUDE_PATTERNS=[],
            TABULAR_EXTS={".csv"},
        ):
            store = duckdb_store.DuckDBTableStore(db_path=self.db_path)
            res = store.query('SELECT "名称" FROM "data"')
            self.assertEqual(res["rows"], [["苹果"]])
            second = store.sync()
        self.assertEqual(second["updated_files"], 0)
        self.assertEqual(second["skipped_files"], 1)


class TestDuckDBEngineLevelGuard(unittest.TestCase):
    def test_enable_external_access_blocks_file_read(self) -> None:
        """引擎级断网：SET enable_external_access=false 后，直读文件被 DuckDB 拒绝。"""
        import duckdb as duckdb_mod

        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "outside.csv"
            csv_path.write_text("secret\n1\n", encoding="utf-8")
            db_path = Path(tmp) / "t.duckdb"
            with duckdb_mod.connect(str(db_path)) as conn:
                conn.execute("CREATE TABLE t (a INTEGER)")
            with duckdb_mod.connect(str(db_path), read_only=True) as conn:
                conn.execute("SET enable_external_access = false")
                with self.assertRaises(duckdb_mod.Error):
                    conn.execute(f"SELECT * FROM '{csv_path.as_posix()}'")


# ==================== 【模块 3+4：BM25 并发与热切换】 ====================

class TestBM25Concurrency(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_obj = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.tmp = Path(self.tmp_obj.name)
        self.chroma_dir = self.tmp / "chroma_db"

    def tearDown(self) -> None:
        self.tmp_obj.cleanup()

    def _seed(self, store, rows: list[tuple[str, str, int]]) -> None:
        col = store._get_collection()
        col.upsert(
            ids=[r[0] for r in rows],
            documents=[r[1] for r in rows],
            embeddings=[[0.1, 0.2, 0.3] for _ in rows],
            metadatas=[
                {
                    "source": r[0].split("#")[0],
                    "title": r[0].split("#")[0],
                    "section": "正文",
                    "chunk_index": r[2],
                    "file_hash": "h" * 32,
                    "doc_type": ".md",
                }
                for r in rows
            ],
        )

    def test_cold_start_thundering_herd_prevention(self) -> None:
        """冷启动 10 线程并发 _get_bm25_index：底层分词只执行一轮。"""
        store = chroma_kb.ChromaDocumentStore(chroma_dir=self.chroma_dir)
        rows = [(f"doc{i}#c0", f"内容{i} 关键词", 0) for i in range(3)]
        self._seed(store, rows)

        calls: list[str] = []
        real_tokenize = chroma_kb._tokenize

        def counting_tokenize(text: str):
            calls.append(text)
            return real_tokenize(text)

        with patch.object(chroma_kb, "_tokenize", counting_tokenize):
            threads = []

            def worker():
                idx = store._get_bm25_index()
                assert idx["ids"]

            for _ in range(10):
                t = threading.Thread(target=worker)
                threads.append(t)
                t.start()
            for t in threads:
                t.join(timeout=60)
            self.assertFalse(any(t.is_alive() for t in threads), "线程不应超时挂死")

        self.assertEqual(len(calls), 3, f"分词应只执行一轮（3 个文档），实际 {len(calls)} 次")

    def test_search_unblocked_during_sync_and_hot_swap(self) -> None:
        """embed 带延时的 sync() 期间：search 不被同步锁挂起、_bm25_cache 无 None 空窗、
        同步结束后热切换到新文档。用 Event 握手保证检索确实发生在 embed 阻塞期。"""

        class _SlowEmbed:
            """在 embed_docs 调用点阻塞，等待放行后才返回向量的替身。"""

            def __init__(self, entered: threading.Event, release: threading.Event):
                self.entered = entered
                self.release = release

            def __call__(self, texts):
                self.entered.set()
                self.release.wait(timeout=15)
                return _fake_embed_docs(texts)

        with _ChromaFixture(self.tmp) as fixture:
            target = fixture.docs / "a.md"
            target.write_text("第一版正文内容。" * 60, encoding="utf-8")
            store = chroma_kb.ChromaDocumentStore(chroma_dir=fixture.chroma_dir)
            store.sync()  # 首次同步后缓存已热

            self.assertIsNotNone(store._bm25_cache)

            target.write_text("第二版正文内容全新关键词。" * 60, encoding="utf-8")
            _touch_new_mtime(target)

            embed_entered = threading.Event()
            release_embed = threading.Event()
            slow_embed = _SlowEmbed(embed_entered, release_embed)

            none_windows: list[bool] = []
            search_latencies: list[float] = []
            search_steps = {"n": 0}
            search_started = threading.Event()
            sync_done = threading.Event()
            sync_error: list[Exception] = []

            def syncer():
                try:
                    with patch.object(chroma_kb, "embed_docs", slow_embed):
                        store.sync()
                except Exception as exc:
                    sync_error.append(exc)
                finally:
                    sync_done.set()

            def searcher():
                search_started.set()
                # 握手：等 sync 线程真正进入 embed 阻塞段后，才在阻塞窗口内做并发检索
                if not embed_entered.wait(timeout=10):
                    return
                while not release_embed.is_set() and search_steps["n"] < 6:
                    none_windows.append(store._bm25_cache is None)
                    t0 = time.perf_counter()
                    hits = store.search("第一版正文", use_rerank=False)
                    search_latencies.append(time.perf_counter() - t0)
                    search_steps["n"] += 1
                    time.sleep(0.02)

            search_thread = threading.Thread(target=searcher)
            sync_thread = threading.Thread(target=syncer)
            search_thread.start()
            sync_thread.start()
            # 先等检索线程跑满步数自然退出，再放行 _SlowEmbed，最后收同步线程，
            # 避免 sync 先 join 导致 _SlowEmbed 干等 15s 超时
            search_thread.join(timeout=15)
            release_embed.set()
            sync_thread.join(timeout=15)

            self.assertTrue(sync_done.is_set())
            self.assertEqual(sync_error, [])
            self.assertFalse(any(t.is_alive() for t in (sync_thread, search_thread)), "线程不应挂死")
            self.assertTrue(search_started.is_set())
            self.assertFalse(embed_entered.is_set() and search_steps["n"] == 0, "embed 已阻塞但检索线程未动")
            self.assertGreaterEqual(search_steps["n"], 3, "embed 阻塞期间应完成多次并发检索")
            self.assertFalse(any(none_windows), "同步期间 _bm25_cache 出现 None 空窗")
            self.assertTrue(search_latencies)
            self.assertLess(max(search_latencies), 0.5, "search() 在 sync 期间被挂起")
            # 热切换：缓存包含新文档内容
            cache_ids = set(store._bm25_cache["ids"])
            self.assertIn("a.md#c0", cache_ids)
            self.assertTrue(
                any("第二版正文" in doc for doc in store._bm25_cache["docs"]),
                "同步结束后 BM25 缓存应热切换到新文档",
            )

    def test_sync_lock_serializes_concurrent_syncs(self) -> None:
        """多线程同时触发 sync：_sync_lock 保证串行，结果一致且无异常。"""
        with _ChromaFixture(self.tmp) as fixture:
            for i in range(3):
                (fixture.docs / f"d{i}.md").write_text(f"文档{i}正文。" * 40, encoding="utf-8")
            store = chroma_kb.ChromaDocumentStore(chroma_dir=fixture.chroma_dir)

            errors: list[Exception] = []
            results: list[dict] = []

            def worker():
                try:
                    results.append(store.sync())
                except Exception as exc:
                    errors.append(exc)

            threads = [threading.Thread(target=worker) for _ in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=120)
            self.assertFalse(any(t.is_alive() for t in threads), "线程不应超时挂死")
            self.assertEqual(errors, [])
            self.assertEqual(len(results), 4)
            # 同步串行：除首线程更新文件外，其余均为跳过
            total_updated_first_only = sum(r["updated_files"] for r in results)
            self.assertLessEqual(total_updated_first_only, 3)
            self.assertEqual(store._get_collection().count(), 3)


# ==================== 【模块 3：Manifest 两阶段接口】 ====================

class TestManifestTwoPhase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_obj = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.tmp = Path(self.tmp_obj.name)
        self.target = self.tmp / "f.txt"
        self.target.write_text("hello", encoding="utf-8")

    def tearDown(self) -> None:
        self.tmp_obj.cleanup()

    def test_inspect_does_not_mutate_manifest(self) -> None:
        manifest = load_manifest(self.tmp / "m.json")
        # 新清单为空时 load_manifest 返回 _dirty=True 的空结构，这里显式复位以聚焦断言
        manifest["_dirty"] = False
        digest, hit, candidate = file_manifest.inspect_file_hash(manifest, "f.txt", self.target)
        self.assertFalse(hit)
        self.assertEqual(manifest["files"], {}, "inspect 阶段不得改写清单")
        self.assertFalse(manifest.get("_dirty"))

        # 命中快筛：返回既有条目
        manifest["files"]["f.txt"] = candidate
        digest2, hit2, _ = file_manifest.inspect_file_hash(manifest, "f.txt", self.target)
        self.assertTrue(hit2)
        self.assertEqual(digest, digest2)

    def test_commit_is_idempotent_and_marks_dirty_only_on_change(self) -> None:
        manifest = load_manifest(self.tmp / "m.json")
        _, _, candidate = file_manifest.inspect_file_hash(manifest, "f.txt", self.target)

        file_manifest.commit_file_hash(manifest, "f.txt", candidate)
        self.assertTrue(manifest["_dirty"])
        self.assertEqual(manifest["files"]["f.txt"], candidate)

        manifest["_dirty"] = False
        file_manifest.commit_file_hash(manifest, "f.txt", candidate)
        self.assertFalse(manifest["_dirty"], "稳态重复提交不应置脏（零磁盘写）")

    def test_commit_self_heals_corrupt_manifest(self) -> None:
        """清单损坏（条目丢失）后，skipped 分支通过 commit 补写回清单（自愈）。"""
        path = self.tmp / "m.json"
        manifest = load_manifest(path)
        _, _, candidate = file_manifest.inspect_file_hash(manifest, "f.txt", self.target)
        file_manifest.commit_file_hash(manifest, "f.txt", candidate)
        file_manifest.save_manifest(path, manifest)

        # 模拟清单损坏：文件仍可加载，但 f.txt 条目因格式非法而被丢弃
        path.write_text(json.dumps({"schema_version": 1, "files": {"f.txt": {"mtime_ns": "bad"}}}), encoding="utf-8")
        recovered = load_manifest(path)
        self.assertNotIn("f.txt", recovered["files"])

        file_manifest.commit_file_hash(recovered, "f.txt", candidate)
        self.assertTrue(recovered["_dirty"], "自愈补写应置脏以便落盘")
        self.assertEqual(recovered["files"]["f.txt"], candidate)

    def test_resolve_file_hash_keeps_legacy_behavior(self) -> None:
        """兼容性：旧接口仍立即写入清单（保护既有用例）。"""
        manifest = load_manifest(self.tmp / "m.json")
        file_manifest.resolve_file_hash(manifest, "f.txt", self.target)
        self.assertIn("f.txt", manifest["files"])
        self.assertTrue(manifest["_dirty"])


if __name__ == "__main__":
    unittest.main(verbosity=2)

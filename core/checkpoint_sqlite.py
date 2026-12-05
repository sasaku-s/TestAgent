"""
【线程隔离 SQLite Checkpoint 存储：core/checkpoint_sqlite.py】
解决原生 SqliteSaver 的单连接多线程并发缺陷：
- 原生实现把一个 sqlite3.Connection 喂给全局单例，靠一把实例级 lock 串行所有线程；
  WAL 只解决多连接/多进程并发，解决不了单连接上的事务交错与 InterfaceError。
- 本模块按「线程本地连接」重构：
  1. ThreadLocalSqlitePool：每个业务线程懒创建独立 Connection（WAL + busy_timeout +
     synchronous=NORMAL），代理 cursor/execute/commit 等接口保持与 SqliteSaver 的兼容；
     close() 幂等，关闭后再次 get_conn() 自动重建（兼容既有单测回收契约）。
  2. ThreadSafeSqliteSaver：重写 setup()（双重检查锁）与 cursor()（不再持全局 lock；
     异常时 rollback 当前线程事务，正常时按需 commit），多用户并发互不阻塞。
"""

import logging
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver

logger = logging.getLogger("rag_agent")

_SETUP_SQL = """
PRAGMA journal_mode=WAL;
CREATE TABLE IF NOT EXISTS checkpoints (
    thread_id TEXT NOT NULL,
    checkpoint_ns TEXT NOT NULL DEFAULT '',
    checkpoint_id TEXT NOT NULL,
    parent_checkpoint_id TEXT,
    type TEXT,
    checkpoint BLOB,
    metadata BLOB,
    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
);
CREATE TABLE IF NOT EXISTS writes (
    thread_id TEXT NOT NULL,
    checkpoint_ns TEXT NOT NULL DEFAULT '',
    checkpoint_id TEXT NOT NULL,
    task_id TEXT NOT NULL,
    task_path TEXT NOT NULL DEFAULT '',
    idx INTEGER NOT NULL,
    channel TEXT NOT NULL,
    type TEXT,
    value BLOB,
    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
);
"""


class ThreadLocalSqlitePool:
    """
    线程本地 SQLite 连接池（惰性建连）：
    - import 阶段不创建目录、不打开连接，消除导入期副作用；
    - 每个线程首次 get_conn() 时创建独立 sqlite3.Connection 并配置 WAL；
    - 线程连接登记在受锁保护的集合中，close() 统一回收（幂等，可重建）。
    """

    def __init__(self, db_path: Path, timeout: float = 30.0) -> None:
        self.db_path = Path(db_path)
        self.timeout = timeout
        self._local = threading.local()
        self._connections: set[sqlite3.Connection] = set()
        self._registry_lock = threading.Lock()
        # 冷启动并发保护：WAL 切换需要文件独占锁，必须由首个连接在锁内一次性完成
        self._init_lock = threading.Lock()
        self._wal_initialized = False

    def _new_connection(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(
            str(self.db_path), timeout=self.timeout, check_same_thread=False
        )
        try:
            # 先给本连接可重试的 busy_timeout（与 timeout 对齐），再做需要独占锁的 WAL 切换
            conn.execute("PRAGMA busy_timeout=30000;")
            with self._init_lock:
                if not self._wal_initialized:
                    conn.execute("PRAGMA journal_mode=WAL;")
                    self._wal_initialized = True
            conn.execute("PRAGMA synchronous=NORMAL;")
        except BaseException:
            # 创建中途失败必须关闭句柄，避免文件被占用（Windows WinError 32）
            try:
                conn.close()
            except sqlite3.Error:
                pass
            raise
        return conn

    def get_conn(self) -> sqlite3.Connection:
        """获取当前线程专属连接；不存在则懒创建并登记。close() 之后调用会自动重建。"""
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = self._new_connection()
            with self._registry_lock:
                self._connections.add(conn)
            self._local.conn = conn
        return conn

    # ---- 供 SqliteSaver 内部（如 list() 中的 self.conn.cursor()）直接使用的代理 ----
    def cursor(self) -> sqlite3.Cursor:
        return self.get_conn().cursor()

    def execute(self, sql: str, *args):
        return self.get_conn().execute(sql, *args)

    def executescript(self, script: str) -> None:
        return self.get_conn().executescript(script)

    def commit(self) -> None:
        self.get_conn().commit()

    def rollback(self) -> None:
        self.get_conn().rollback()

    def close(self) -> None:
        """幂等关闭全部已登记线程连接并清理状态；之后 get_conn() 可自动重建。"""
        with self._registry_lock:
            conns = list(self._connections)
            self._connections.clear()
        for conn in conns:
            try:
                conn.close()
            except sqlite3.Error:
                pass
        # 丢弃所有线程本地引用：老线程下次访问会走 _new_connection 重建
        self._local = threading.local()
        # WAL 已随 journal_mode 持久化在库文件中；重建后仍需重新初始化（如换了新库文件）
        self._wal_initialized = False


class ThreadSafeSqliteSaver(SqliteSaver):
    """
    线程安全的 SqliteSaver：
    - self.conn 是 ThreadLocalSqlitePool，get_tuple/put/put_writes/list 所有的
      self.conn.cursor()/execute 均落在当前线程自己的连接上；
    - cursor() 不再持有实例级全局 lock，跨线程天然隔离；
    - cursor(transaction=True) 正常路径 commit，异常路径先 rollback 再重抛。
    """

    def __init__(self, conn: ThreadLocalSqlitePool) -> None:
        super().__init__(conn)  # 父类只做赋值 + serde 初始化，把 pool 当 conn 传入
        self.is_setup = False
        self._setup_lock = threading.Lock()

    def setup(self) -> None:
        """双重检查锁建表：仅首个线程执行迁移语句，其余线程直接返回。"""
        if self.is_setup:
            return
        with self._setup_lock:
            if self.is_setup:
                return
            conn = self.conn.get_conn()
            conn.executescript(_SETUP_SQL)
            # sqlite 没有 ADD COLUMN IF NOT EXISTS：迁移旧库（无 task_path 列时补列）
            try:
                conn.execute("ALTER TABLE writes ADD COLUMN task_path TEXT NOT NULL DEFAULT ''")
            except sqlite3.OperationalError as e:
                if "readonly database" in str(e):
                    self._has_task_path = False
                elif "duplicate column name" not in str(e):
                    raise
            conn.commit()
            self.is_setup = True

    @contextmanager
    def cursor(self, transaction: bool = True):
        """线程专属游标：无全局锁；异常回滚当前线程事务，正常按需提交。"""
        self.setup()
        conn = self.conn.get_conn()
        cur = conn.cursor()
        try:
            yield cur
        except BaseException:
            if conn.in_transaction:
                try:
                    conn.rollback()
                except sqlite3.Error:
                    logger.warning("checkpoint_cursor_rollback_failed", exc_info=True)
            raise
        else:
            if transaction:
                conn.commit()
        finally:
            cur.close()

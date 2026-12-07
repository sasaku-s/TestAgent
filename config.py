"""
【模块 1：全局配置中心 config.py】
支持 `.env` 自动加载 + `workspace.yaml` 多资料库隔离 + 环境变量覆盖（优先级：环境变量 > .env > workspace.yaml > 默认值）。
"""

import importlib.util
import os
import re
from pathlib import Path

import yaml
from dotenv import load_dotenv

# ==================== 【块 1】加载 .env 与 workspace.yaml ====================
PROJECT_DIR = Path(__file__).resolve().parent


def _load_env_file() -> None:
    """按 ENV_FILE -> PROJECT_DIR/.env -> CWD/.env 顺序加载，override=False 保证外部环境变量优先。"""
    explicit_env = os.environ.get("ENV_FILE", "").strip()
    if explicit_env:
        env_path = Path(explicit_env).expanduser()
        if not env_path.is_absolute():
            env_path = (PROJECT_DIR / env_path).resolve()
        if env_path.exists():
            load_dotenv(env_path, override=False)
        return

    for candidate in (PROJECT_DIR / ".env", Path.cwd() / ".env"):
        if candidate.exists():
            load_dotenv(candidate, override=False)
            return


def _sanitize_socks_proxy_env() -> None:
    """若系统注入了 socks 代理但当前环境未安装 socksio，自动清理以避免 httpx 启动报错。"""
    if importlib.util.find_spec("socksio") is not None:
        return
    for key in ("ALL_PROXY", "all_proxy", "HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"):
        val = os.environ.get(key, "").strip().lower()
        if val.startswith("socks"):
            os.environ.pop(key, None)


_load_env_file()
_sanitize_socks_proxy_env()


def _resolve_path(raw: str | Path, base: Path) -> Path:
    p = Path(raw).expanduser()
    return p if p.is_absolute() else (base / p).resolve()


def _expand_env_vars(raw: str) -> str:
    """将 ${VAR} 占位符替换为当前环境变量值（未设置时替换为空串）。"""
    return re.sub(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}", lambda m: os.environ.get(m.group(1), ""), raw)


def _env_int(name: str, default: int) -> int:
    """读取整型环境变量；缺失或格式非法时回退默认值。"""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _load_workspace_config() -> tuple[dict, Path, Path | None]:
    explicit = os.environ.get("WORKSPACE_CONFIG", "").strip()
    if explicit:
        cfg_path = _resolve_path(explicit, PROJECT_DIR)
        if not cfg_path.exists():
            raise FileNotFoundError(f"指定的 WORKSPACE_CONFIG 不存在：{cfg_path}")
    else:
        default_cfg = PROJECT_DIR / "workspace.yaml"
        if not default_cfg.exists():
            return {}, PROJECT_DIR, None
        cfg_path = default_cfg

    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"workspace 配置文件格式错误（应为 YAML 字典）：{cfg_path}")
    return raw, cfg_path.parent, cfg_path


_WS_CFG, CONFIG_BASE_DIR, WORKSPACE_CONFIG_PATH = _load_workspace_config()
_STORAGE_CFG = _WS_CFG.get("storage") if isinstance(_WS_CFG.get("storage"), dict) else {}

# ==================== 【块 2】知识库档案与存储隔离路径 ====================
WORKSPACE_NAME = str(_WS_CFG.get("name") or "通用知识库助手").strip()
WORKSPACE_DESCRIPTION = str(
    _WS_CFG.get("description")
    or "支持多格式文档（Markdown / TXT / PDF / Word / Excel / CSV）检索与问答的通用知识库。"
).strip()

_env_kb_dirs = os.environ.get("KNOWLEDGE_BASE_DIR", "").strip()
if _env_kb_dirs:
    _raw_docs_dirs = [part.strip() for part in _env_kb_dirs.split(os.pathsep) if part.strip()]
    _docs_base = PROJECT_DIR
else:
    _yaml_dirs = _WS_CFG.get("docs_dirs")
    if isinstance(_yaml_dirs, str):
        _raw_docs_dirs = [_yaml_dirs]
    elif isinstance(_yaml_dirs, list) and _yaml_dirs:
        _raw_docs_dirs = [str(d).strip() for d in _yaml_dirs if str(d).strip()]
    else:
        _raw_docs_dirs = ["./docs"]
    _docs_base = CONFIG_BASE_DIR

DOCS_DIRS: list[Path] = [_resolve_path(d, _docs_base) for d in _raw_docs_dirs]

_raw_include_dirs = _WS_CFG.get("include_dirs") or []
INCLUDE_DIRS: list[str] = [str(d).strip() for d in _raw_include_dirs if str(d).strip()]

_raw_excludes = _WS_CFG.get("exclude_patterns")
if isinstance(_raw_excludes, list):
    EXCLUDE_PATTERNS: list[str] = [str(p).strip() for p in _raw_excludes if str(p).strip()]
else:
    EXCLUDE_PATTERNS = ["~$*", ".git/*"]

DOC_TEXT_EXTS = {".md", ".txt", ".pdf", ".docx"}
TABULAR_EXTS = {".xlsx", ".csv"}
SUPPORTED_EXTS = DOC_TEXT_EXTS | TABULAR_EXTS

STORAGE_BACKEND = (
    os.environ.get("STORAGE_BACKEND") or str(_STORAGE_CFG.get("backend") or "chroma")
).strip().lower()

_env_storage_dir = os.environ.get("STORAGE_DIR", "").strip()
if _env_storage_dir:
    STORAGE_DIR = _resolve_path(_env_storage_dir, PROJECT_DIR)
elif _STORAGE_CFG.get("storage_dir"):
    STORAGE_DIR = _resolve_path(str(_STORAGE_CFG["storage_dir"]), CONFIG_BASE_DIR)
else:
    STORAGE_DIR = PROJECT_DIR / "data" / "default"

# 统一收口运行时目录：换库时向量库、会话存档、联网状态、上传/导出文件全部物理隔离
DATA_DIR: Path = STORAGE_DIR
UPLOAD_DIR: Path = STORAGE_DIR / "uploads"

_env_chroma_dir = os.environ.get("CHROMA_DIR", "").strip()
CHROMA_DIR: Path = (
    _resolve_path(_env_chroma_dir, PROJECT_DIR)
    if _env_chroma_dir
    else (STORAGE_DIR / "chroma_db")
)

_env_prompt = os.environ.get("PROMPT_FILE", "").strip()
if _env_prompt:
    PROMPT_FILE = _resolve_path(_env_prompt, PROJECT_DIR)
elif _WS_CFG.get("prompt_file"):
    PROMPT_FILE = _resolve_path(str(_WS_CFG["prompt_file"]), CONFIG_BASE_DIR)
else:
    PROMPT_FILE = PROJECT_DIR / "prompts" / "system_default.txt"

_env_model_cache = os.environ.get("MODEL_CACHE_DIR", "").strip()
MODEL_CACHE_DIR: Path = (
    _resolve_path(_env_model_cache, PROJECT_DIR)
    if _env_model_cache
    else (PROJECT_DIR / "models")
)

EXPORT_FONT_PATH = os.environ.get("EXPORT_FONT_PATH", "").strip()

# ==================== 【块 3】可插拔 Embedding & Rerank 配置 ====================
EMBED_PROVIDER = os.environ.get("EMBED_PROVIDER", "local").strip().lower()
EMBED_MODEL = os.environ.get("EMBED_MODEL", "BAAI/bge-small-zh-v1.5").strip()
EMBED_API_BASE = os.environ.get("EMBED_API_BASE", "").strip()
EMBED_API_KEY = os.environ.get("EMBED_API_KEY", "").strip()
QUERY_INSTRUCTION = os.environ.get(
    "EMBED_QUERY_INSTRUCTION",
    "为这个句子生成表示以用于检索相关文章：",
)
# API Embedding 受控并发：batch 大小、并发上限、429/5xx 最大重试次数
EMBED_BATCH_SIZE = max(1, _env_int("EMBED_BATCH_SIZE", 32))
EMBED_MAX_CONCURRENCY = max(1, _env_int("EMBED_MAX_CONCURRENCY", 4))
EMBED_MAX_RETRIES = max(0, _env_int("EMBED_MAX_RETRIES", 3))

RERANK_PROVIDER = os.environ.get("RERANK_PROVIDER", "local").strip().lower()
RERANK_MODEL = os.environ.get("RERANK_MODEL", "BAAI/bge-reranker-base").strip()
RERANK_API_BASE = os.environ.get("RERANK_API_BASE", "").strip()
RERANK_API_KEY = os.environ.get("RERANK_API_KEY", "").strip()
ENABLE_RERANK = RERANK_PROVIDER != "none"

# ==================== 【块 4】切块、混合检索与记忆阈值 ====================
# 切块参数开放配置（优先级：环境变量 > .env > workspace.yaml `chunking:` 节 > 默认值），
# 并做防御性边界钳制，防止误配 overlap >= size 导致切块零步进死循环。
_CHUNKING_CFG = _WS_CFG.get("chunking") if isinstance(_WS_CFG.get("chunking"), dict) else {}


def _resolve_chunk_int(env_name: str, yaml_key: str, default: int) -> int:
    """按 环境变量 > workspace.yaml > 默认值 的顺序解析整型切块参数。"""
    raw = os.environ.get(env_name, "").strip()
    if raw:
        try:
            return int(raw)
        except ValueError:
            pass
    raw_yaml = _CHUNKING_CFG.get(yaml_key)
    if raw_yaml is not None and str(raw_yaml).strip():
        try:
            return int(raw_yaml)
        except (ValueError, TypeError):
            pass
    return default


_CHUNK_SIZE_RAW = _resolve_chunk_int("CHUNK_SIZE", "chunk_size", 400)
_CHUNK_OVERLAP_RAW = _resolve_chunk_int("CHUNK_OVERLAP", "chunk_overlap", 60)
_MIN_CHUNK_CHARS_RAW = _resolve_chunk_int("MIN_CHUNK_CHARS", "min_chunk_chars", 20)

CHUNK_SIZE = max(64, _CHUNK_SIZE_RAW)
CHUNK_OVERLAP = min(max(0, _CHUNK_OVERLAP_RAW), CHUNK_SIZE // 2)
MIN_CHUNK_CHARS = min(max(1, _MIN_CHUNK_CHARS_RAW), CHUNK_SIZE)

# 切块方案指纹：写入每个 chunk 元数据。参数变化或切块算法升级时 sync() 自动检测
# 并重切全部文档；参数未变时二次 sync() 依旧按 file_hash 命中跳过。
CHUNK_PROFILE = f"r1:{CHUNK_SIZE}:{CHUNK_OVERLAP}:{MIN_CHUNK_CHARS}"

HYBRID_RECALL_K = 20         # BM25 和向量检索各召回前 20 条（必须明显大于最终 TOP_K）
RRF_K = 60                   # RRF 倒数排名融合平滑常数：score += 1 / (60 + rank)
RERANK_CANDIDATES = 12       # RRF 融合后送进 Rerank 精排的候选条数
KB_TOP_K = 4                 # 最终喂给大模型的知识块数量
KB_MAX_DISTANCE = 0.70       # 向量召回阶段的宽松余弦距离上限（精排交给 Rerank）

CRAG_MIN_SCORE = 0.30        # Rerank 最高分低于此值，判定为首次检索可能搜偏
CRAG_MAX_RETRIES = 1         # 单轮最多自动改写重搜 1 次，防止超纲题死循环

MEMORY_TOP_K = 3             # 每次查长期记忆默认返回最相关的 3 条
MEMORY_MAX_DISTANCE = 0.55   # 长期记忆余弦距离上限（宁缺毋滥，防无关记忆误导模型）
MEMORY_CONFLICT_TOP_K = 5    # 写入前最多捞出最相近的 5 条旧记忆做冲突比对
MEMORY_CONFLICT_MAX_DISTANCE = 0.65

# ==================== 【块 5】大模型 API 配置 ====================
LLM_API_KEY = (
    os.environ.get("LLM_API_KEY") or os.environ.get("DEEPSEEK_API_KEY") or ""
).strip()
LLM_MODEL = os.environ.get("LLM_MODEL", "deepseek-chat").strip()
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "https://api.deepseek.com").strip()
LLM_TIMEOUT = 30.0           # 单次请求超时 30 秒，防止外部接口卡死
LLM_MAX_RETRIES = 2          # 遇到网络抖动自动重试 2 次
LLM_STREAM_USAGE = (
    os.environ.get("LLM_STREAM_USAGE", "true").strip().lower()
    not in ("0", "false", "no", "off")
)  # 流式请求是否携带 stream_options.include_usage；老网关不支持时可显式关闭

# 可选快模型配置：未显式配置时自动回退主模型，供摘要压缩 / CRAG 改写 / 记忆消解分流
FAST_LLM_MODEL = os.environ.get("FAST_LLM_MODEL", "").strip() or LLM_MODEL
FAST_LLM_BASE_URL = os.environ.get("FAST_LLM_BASE_URL", "").strip() or LLM_BASE_URL
FAST_LLM_API_KEY = (os.environ.get("FAST_LLM_API_KEY") or "").strip() or LLM_API_KEY
_FAST_LLM_TIMEOUT_RAW = (os.environ.get("FAST_LLM_TIMEOUT") or "").strip()
FAST_LLM_TIMEOUT_EXPLICIT = bool(_FAST_LLM_TIMEOUT_RAW)  # 是否由环境变量显式覆盖
FAST_LLM_TIMEOUT = float(_FAST_LLM_TIMEOUT_RAW or "15.0")

MAX_HISTORY_MESSAGES = 20    # 每次发给模型最多保留最近 20 条消息，防止爆 Token
RECURSION_LIMIT = int(os.environ.get("RECURSION_LIMIT", "24"))  # LangGraph 单轮步数上限，防死循环同时兼容多表 JOIN

# ==================== 【块 6】上下文滚动摘要与 Observation Masking ====================
COMPRESS_TRIGGER_CHARS = 12000  # 历史总字数超过该阈值时触发摘要压缩
COMPRESS_KEEP_TURNS = 4         # 压缩后保留最近 4 轮完整原文（按用户消息切分）
SUMMARY_HARD_CAP = 2000         # 摘要正文硬上限，防止摘要自己越滚越大
TOOL_MASK_MIN_CHARS = 300       # 超过该字数的旧轮次工具返回会被折叠为占位摘要

# 上下文压缩异步后置（方案B）：true 时常规压缩在回合结束后台执行（问答零阻塞），
# false 时完全退回原图内 12000 字同步压缩模式
_env_compress_async = (os.environ.get("COMPRESS_ASYNC_ENABLED") or "").strip().lower()
COMPRESS_ASYNC_ENABLED: bool = _env_compress_async not in {"0", "false", "no", "off"}
# 异步模式下的图首硬上限同步熔断阈值：超过即放弃后台化、在图内同步兜底压缩，
# 取值不允许低于常规触发阈值（空串 / 非法值回退默认 30000 下限）
_env_hard_sync_chars = (os.environ.get("COMPRESS_HARD_SYNC_CHARS") or "").strip()
try:
    _COMPRESS_HARD_SYNC_CHARS_CFG = int(_env_hard_sync_chars)
except ValueError:
    _COMPRESS_HARD_SYNC_CHARS_CFG = 30000
COMPRESS_HARD_SYNC_CHARS = max(_COMPRESS_HARD_SYNC_CHARS_CFG, COMPRESS_TRIGGER_CHARS)

# ==================== 【块 7】结构化表格（DuckDB）与外部只读数据库 ====================
_TABULAR_CFG = _WS_CFG.get("tabular") if isinstance(_WS_CFG.get("tabular"), dict) else {}

_env_tab_enabled = os.environ.get("TABULAR_ENABLED", "").strip().lower()
if _env_tab_enabled:
    TABULAR_ENABLED: bool = _env_tab_enabled in {"1", "true", "yes", "on"}
else:
    TABULAR_ENABLED = bool(_TABULAR_CFG.get("enabled", True))

_env_duckdb = os.environ.get("DUCKDB_PATH", "").strip()
if _env_duckdb:
    DUCKDB_PATH: Path = _resolve_path(_env_duckdb, PROJECT_DIR)
elif _TABULAR_CFG.get("duckdb_path"):
    DUCKDB_PATH = _resolve_path(str(_TABULAR_CFG["duckdb_path"]), CONFIG_BASE_DIR)
else:
    DUCKDB_PATH = STORAGE_DIR / "tables.duckdb"

INDEX_TABLE_SCHEMA_TO_KB: bool = bool(_TABULAR_CFG.get("index_schema_to_kb", True))


def _parse_external_databases() -> list[dict]:
    raw_list = _WS_CFG.get("databases") or []
    if not isinstance(raw_list, list):
        raise ValueError("workspace.yaml 中的 databases 必须是列表。")

    parsed: list[dict] = []
    seen_names: set[str] = set()
    for item in raw_list:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        if not name:
            continue
        if name.lower() in {"local", "all"}:
            raise ValueError(f"外部数据库别名不能使用保留字 '{name}'（保留字：local / all）。")
        if name in seen_names:
            raise ValueError(f"外部数据库别名重复：{name}")

        raw_url = str(item.get("url") or "").strip()
        expanded_url = _expand_env_vars(raw_url).strip()
        if not expanded_url:
            continue

        allow = {str(t).strip().lower() for t in (item.get("allow_tables") or []) if str(t).strip()}
        deny = {str(t).strip().lower() for t in (item.get("deny_tables") or []) if str(t).strip()}
        parsed.append({
            "name": name,
            "description": str(item.get("description") or "").strip(),
            "url": expanded_url,
            "allow_tables": allow,
            "deny_tables": deny,
        })
        seen_names.add(name)
    return parsed


EXTERNAL_DATABASES: list[dict] = _parse_external_databases()

SQL_MAX_ROWS = 50
SQL_TIMEOUT_SECONDS = 10

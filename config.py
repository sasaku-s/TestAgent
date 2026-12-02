"""
【模块 1：全局配置中心 config.py】
支持通过环境变量覆盖知识库路径与模型缓存目录，开箱即用，同时兼容本地 Obsidian Vault。
"""

import os
from pathlib import Path

# ==================== 【块 1】路径配置（环境变量优先，默认使用项目内目录） ====================
PROJECT_DIR = Path(__file__).parent

# 知识库根目录：默认读取项目自带的 ./docs；也可设置环境变量 KNOWLEDGE_BASE_DIR 指向 Obsidian Vault
VAULT_DIR = Path(os.environ.get("KNOWLEDGE_BASE_DIR", str(PROJECT_DIR / "docs")))

# 当 VAULT_DIR 下存在这些子目录时按目录筛选；若都不存在则自动扫描 VAULT_DIR 下全部 .md 文件
INCLUDE_DIRS = [
    "01 Python词句",
    "02 Agent代码讲解",
    "04 方法与工具",
    "05 Agent项目笔记",
    "06 项目文档",
    "07 开发名词",
    "09 项目实战",
    "10 练习",
    "11 LangGraph 实战",
]

# 排除纯链接汇总页，避免干扰正文检索
EXCLUDE_FILES = {"开发名词索引", "索引", "速查索引", "每日总结索引"}
SUPPORTED_EXTS = {".md", ".txt", ".pdf", ".docx", ".xlsx", ".csv"}

# Chroma 向量库本地持久化目录（支持通过环境变量 CHROMA_DIR 隔离评测库）
CHROMA_DIR = Path(os.environ.get("CHROMA_DIR", str(PROJECT_DIR / "chroma_db")))

# 运行时用户数据目录（联网开关 web.json、对话压缩归档 archive/）
DATA_DIR = PROJECT_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"

# 本地 Embedding / Rerank 模型缓存目录（可通过 MODEL_CACHE_DIR 复用本机已有缓存）
MODEL_CACHE_DIR = Path(os.environ.get("MODEL_CACHE_DIR", str(PROJECT_DIR / "models")))

# ==================== 【块 2】Embedding 模型与切块参数 ====================
EMBED_MODEL = "BAAI/bge-small-zh-v1.5"
QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："

CHUNK_SIZE = 400
CHUNK_OVERLAP = 60
MIN_CHUNK_CHARS = 20

# ==================== 【块 3】混合检索、Rerank 与记忆阈值 ====================
HYBRID_RECALL_K = 20         # BM25 和向量检索各召回前 20 条（必须明显大于最终 TOP_K）
RRF_K = 60                   # RRF 倒数排名融合平滑常数：score += 1 / (60 + rank)
RERANK_CANDIDATES = 12       # RRF 融合后送进 Rerank 交叉编码器精排的候选条数
NOTES_TOP_K = 4              # 最终喂给大模型的笔记块数量
NOTES_MAX_DISTANCE = 0.70    # 向量召回阶段的宽松余弦距离上限（精排交给 Rerank）

ENABLE_RERANK = True         # 是否启用交叉编码器精排（离线或加载失败时会自动降级为 RRF）
RERANK_MODEL = "BAAI/bge-reranker-base"
CRAG_MIN_SCORE = 0.30        # Rerank 最高分低于此值，判定为首次检索可能搜偏
CRAG_MAX_RETRIES = 1         # 单轮最多自动改写重搜 1 次，防止超纲题死循环

MEMORY_TOP_K = 3             # 每次查长期记忆默认返回最相关的 3 条
MEMORY_MAX_DISTANCE = 0.55   # 长期记忆余弦距离上限（宁缺毋滥，防无关记忆误导模型）
MEMORY_CONFLICT_TOP_K = 5         # 写入前最多捞出最相近的 5 条旧记忆做冲突比对
MEMORY_CONFLICT_MAX_DISTANCE = 0.65
MEMORY_CONFLICT_TOP_K =5     # 写入前最多捞5条最相近的5条旧记忆做冲突对比
MEMORY_CONFLICT_MAX_DISTANCE=0.65


# ==================== 【块 4】大模型 API 配置 ====================
LLM_MODEL = os.environ.get("LLM_MODEL", "deepseek-chat")
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "https://api.deepseek.com")
LLM_TIMEOUT = 30.0           # 单次请求超时 30 秒，防止外部接口卡死
LLM_MAX_RETRIES = 2          # 遇到网络抖动自动重试 2 次
MAX_HISTORY_MESSAGES = 20    # 每次发给模型最多保留最近 20 条消息，防止爆 Token
RECURSION_LIMIT = 10         # LangGraph 单轮最多走 10 步，防止模型死循环调工具

# ==================== 【块 5】上下文滚动摘要压缩配置 ====================
COMPRESS_TRIGGER_CHARS = 12000  # 历史总字数超过该阈值时触发摘要压缩
COMPRESS_KEEP_TURNS = 4         # 压缩后保留最近 4 轮完整原文（按用户消息切分）
SUMMARY_HARD_CAP = 2000         # 摘要正文硬上限，防止摘要自己越滚越大
TOOL_MASK_MIN_CHARS=300


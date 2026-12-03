"""
【启动预检模块 core/preflight.py】
在拉起 Web UI 或 CLI 之前校验密钥、模型模式、轻量依赖与目录可写性，
把晦涩的启动堆栈转换为可操作的中文化修复提示。
"""

import importlib.util
import sys

from config import (
    DOCS_DIRS,
    EMBED_API_BASE,
    EMBED_API_KEY,
    EMBED_PROVIDER,
    LLM_API_KEY,
    LLM_BASE_URL,
    RERANK_API_BASE,
    RERANK_API_KEY,
    RERANK_PROVIDER,
    STORAGE_DIR,
    UPLOAD_DIR,
)

PLACEHOLDER_KEYS = {
    "sk-your-api-key-here",
    "sk-your-embed-key",
    "sk-your-rerank-key",
    "your-api-key",
    "xxx",
}


def _is_missing_key(value: str) -> bool:
    cleaned = (value or "").strip()
    return not cleaned or cleaned.lower() in PLACEHOLDER_KEYS


def run_preflight() -> list[str]:
    errors: list[str] = []

    # 1. 大模型密钥
    if _is_missing_key(LLM_API_KEY):
        errors.append("未配置有效的 LLM_API_KEY（或 DEEPSEEK_API_KEY），请在 .env 中填写真实密钥。")

    # 2. Embedding 模式检查
    if EMBED_PROVIDER == "api":
        if not (EMBED_API_BASE or LLM_BASE_URL):
            errors.append("EMBED_PROVIDER=api 时必须配置 EMBED_API_BASE（或 LLM_BASE_URL）。")
        if _is_missing_key(EMBED_API_KEY or LLM_API_KEY):
            errors.append("EMBED_PROVIDER=api 时必须配置有效的 EMBED_API_KEY（或 LLM_API_KEY）。")
    elif EMBED_PROVIDER == "local":
        if importlib.util.find_spec("sentence_transformers") is None:
            errors.append(
                "当前 EMBED_PROVIDER=local，但环境为轻量版未安装 sentence-transformers；"
                "请在 .env 中改为 EMBED_PROVIDER=api，或安装 requirements-local.txt。"
            )
    else:
        errors.append(f"不支持的 EMBED_PROVIDER={EMBED_PROVIDER}，可选值：local / api。")

    # 3. Rerank 模式检查
    if RERANK_PROVIDER == "api":
        if not RERANK_API_BASE:
            errors.append("RERANK_PROVIDER=api 时必须配置 RERANK_API_BASE。")
        if _is_missing_key(RERANK_API_KEY or LLM_API_KEY):
            errors.append("RERANK_PROVIDER=api 时必须配置有效的 RERANK_API_KEY（或 LLM_API_KEY）。")
    elif RERANK_PROVIDER == "local":
        if importlib.util.find_spec("sentence_transformers") is None:
            errors.append(
                "当前 RERANK_PROVIDER=local，但环境为轻量版未安装 sentence-transformers；"
                "请在 .env 中改为 RERANK_PROVIDER=api / none，或安装 requirements-local.txt。"
            )
    elif RERANK_PROVIDER != "none":
        errors.append(f"不支持的 RERANK_PROVIDER={RERANK_PROVIDER}，可选值：local / api / none。")

    # 4. 存储与文档目录检查
    for label, target in (("存储目录", STORAGE_DIR), ("上传目录", UPLOAD_DIR)):
        try:
            target.mkdir(parents=True, exist_ok=True)
        except Exception as exc:
            errors.append(f"无法创建{label} {target}：{exc}")

    if not any(d.exists() for d in DOCS_DIRS):
        try:
            DOCS_DIRS[0].mkdir(parents=True, exist_ok=True)
        except Exception as exc:
            errors.append(f"文档目录不存在且自动创建失败（{DOCS_DIRS[0]}）：{exc}")

    return errors


def main() -> int:
    errors = run_preflight()
    if errors:
        print("[启动预检失败] 请先修复以下配置问题：", file=sys.stderr)
        for idx, msg in enumerate(errors, 1):
            print(f"  {idx}. {msg}", file=sys.stderr)
        return 1

    print(
        f"[启动预检通过] Embed={EMBED_PROVIDER} | Rerank={RERANK_PROVIDER} | Storage={STORAGE_DIR}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""
【模块 2.2：文件指纹清单 core/file_manifest.py】
为文档 / 表格增量同步提供 `mtime_ns + size` 快筛：
- 清单命中：直接复用上次记录的 MD5，不读取文件内容
- 清单未命中：以 64KB 分块流式计算 MD5，避免一次性 read_bytes 占满内存
- 清单损坏 / 版本不符：自动降级为全量重算，不影响同步正确性

清单以纯 JSON 落盘，并通过临时文件 + os.replace 原子替换，进程崩溃不会留下半截文件。
"""

import hashlib
import json
import logging
import os
import tempfile
from pathlib import Path

logger = logging.getLogger("rag_agent")

MANIFEST_SCHEMA_VERSION = 1
MD5_CHUNK_SIZE = 64 * 1024


def file_md5(path: Path, chunk_size: int = MD5_CHUNK_SIZE) -> str:
    """以固定大小分块流式计算文件 MD5，避免大文件一次性读入内存。"""
    digest = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(path: Path) -> dict:
    """读取并校验指纹清单；任何异常都返回空清单，保证同步可继续。"""
    empty = {"schema_version": MANIFEST_SCHEMA_VERSION, "files": {}, "_dirty": True}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return empty
    except (OSError, ValueError) as exc:
        logger.warning("file_manifest_load_failed path=%s err=%s", path, exc)
        return empty

    if not isinstance(raw, dict) or raw.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        return empty

    files = raw.get("files")
    if not isinstance(files, dict):
        return empty

    clean: dict[str, dict] = {}
    for rel_path, entry in files.items():
        if not isinstance(rel_path, str) or not isinstance(entry, dict):
            continue
        try:
            mtime_ns = int(entry["mtime_ns"])
            size = int(entry["size"])
        except (KeyError, TypeError, ValueError):
            continue
        digest = entry.get("hash")
        if not isinstance(digest, str) or len(digest) != 32:
            continue
        clean[rel_path] = {"mtime_ns": mtime_ns, "size": size, "hash": digest.lower()}

    return {"schema_version": MANIFEST_SCHEMA_VERSION, "files": clean, "_dirty": False}


def save_manifest(path: Path, manifest: dict) -> bool:
    """原子写回指纹清单；稳态无变更时直接跳过落盘，失败只记日志。"""
    if not manifest.get("_dirty", True) and path.exists():
        return True

    tmp_path: Path | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(
            {key: value for key, value in manifest.items() if key != "_dirty"},
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        fd, tmp_name = tempfile.mkstemp(
            dir=str(path.parent),
            prefix=f"{path.name}.",
            suffix=".tmp",
        )
        os.close(fd)
        tmp_path = Path(tmp_name)
        tmp_path.write_text(payload, encoding="utf-8")
        os.replace(tmp_path, path)
        manifest["_dirty"] = False
        return True
    except OSError as exc:
        logger.warning("file_manifest_save_failed path=%s err=%s", path, exc)
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        return False


def resolve_file_hash(
    manifest: dict,
    rel_path: str,
    path: Path,
    stat_result: os.stat_result | None = None,
) -> tuple[str, bool]:
    """
    返回 (文件 MD5, 是否命中快筛)。
    命中条件必须是 mtime_ns 与 size 同时一致；否则流式计算 MD5 并刷新清单。

    兼容保留：本函数会立即写入内存清单（_dirty 置位）。
    同步流水线应改用 inspect_file_hash + commit_file_hash 两阶段接口，
    避免入库失败后被污染的清单落盘。
    """
    stat_result = stat_result or path.stat()
    mtime_ns = int(stat_result.st_mtime_ns)
    size = int(stat_result.st_size)

    entry = manifest["files"].get(rel_path)
    if entry is not None and entry["mtime_ns"] == mtime_ns and entry["size"] == size:
        return entry["hash"], True

    digest = file_md5(path)
    manifest["files"][rel_path] = {"mtime_ns": mtime_ns, "size": size, "hash": digest}
    manifest["_dirty"] = True
    return digest, False


def inspect_file_hash(
    manifest: dict,
    rel_path: str,
    path: Path,
    stat_result: os.stat_result | None = None,
) -> tuple[str, bool, dict]:
    """
    两阶段接口·阶段一（只读探查）：返回 (文件 MD5, 是否命中快筛, 候选条目)。
    命中快筛返回清单既有条目；未命中流式计算 MD5 并返回候选条目。
    本函数绝不改写 manifest["files"]，也不置 _dirty。
    """
    stat_result = stat_result or path.stat()
    mtime_ns = int(stat_result.st_mtime_ns)
    size = int(stat_result.st_size)

    entry = manifest["files"].get(rel_path)
    if entry is not None and entry["mtime_ns"] == mtime_ns and entry["size"] == size:
        return entry["hash"], True, entry

    digest = file_md5(path)
    candidate = {"mtime_ns": mtime_ns, "size": size, "hash": digest}
    return digest, False, candidate


def commit_file_hash(manifest: dict, rel_path: str, entry: dict) -> None:
    """
    两阶段接口·阶段二（入库成功后提交清单条目）：
    - 条目与清单现状完全一致时不做任何改动，保持 _dirty 为 False（稳态零磁盘写）；
    - 条目有变化（新文件 / 内容更新 / 清单损坏自愈）时写入并置 _dirty。
    """
    if manifest["files"].get(rel_path) != entry:
        manifest["files"][rel_path] = entry
        manifest["_dirty"] = True


def prune_manifest(manifest: dict, keep_paths: set[str]) -> None:
    """删除已从扫描范围消失的条目，防止清单无限膨胀。"""
    kept = {
        rel_path: entry
        for rel_path, entry in manifest["files"].items()
        if rel_path in keep_paths
    }
    if len(kept) != len(manifest["files"]):
        manifest["_dirty"] = True
    manifest["files"] = kept

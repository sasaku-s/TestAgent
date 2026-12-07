"""
【收口迭代切块策略单元测试 tests/test_chunking.py】
覆盖：
1. 自然边界递归切分：段落 → 换行 → 句末标点 → 子句标点 → 字符兜底 的优先级；
2. 小数点（如 48,388.22）不误切；
3. Markdown 表格：整表保护、超长表按行切分并续接表头、正文与表格同块时表头前有换行；
4. 超长无标点字符兜底：内容不丢失且相邻块保留 overlap 重叠字符；
5. 自然边界 overlap：新块前缀为完整句/行，而非半个句子；
6. CHUNK_SIZE / CHUNK_OVERLAP / MIN_CHUNK_CHARS 的环境变量与 workspace.yaml 覆写及防御性钳制；
7. ChromaDocumentStore.sync() 的 CHUNK_PROFILE 感知：参数未变跳过、变化后自动重切并清理尾块。

运行方式：
    python -m unittest tests.test_chunking -v
"""

import importlib
import os
import re
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import core.storage.chroma_kb as chroma_kb


class TestRecursiveSplit(unittest.TestCase):
    """自然边界递归切分核心行为。"""

    def test_short_text_unchanged(self):
        text = "这是一段短文本，不需要切分。"
        self.assertEqual(chroma_kb._recursive_split(text, 400, 60), [text])

    def test_sentence_boundary_no_mid_sentence_cut(self):
        """中文多句正文：每块从句首开始、以句末标点收尾，不拦腰斩断。"""
        sent = "本条规定适用于全部工作人员。"
        text = sent * 20
        pieces = chroma_kb._recursive_split(text, 80, 20)
        self.assertGreater(len(pieces), 1)
        for p in pieces:
            self.assertTrue(p.endswith("。"), f"块未在句末收尾：{p[-10:]!r}")
            self.assertTrue(p.startswith("本条规定"), f"块从句中间开始：{p[:10]!r}")

    def test_decimal_not_cut(self):
        """小数点与小数部分必须在同一块内保持完整。"""
        sentence = "2023年公司实现营业收入48,388.22万元，同比增长较快。"
        text = sentence * 30
        for size, overlap in ((60, 10), (100, 20), (200, 40)):
            pieces = chroma_kb._recursive_split(text, size, overlap)
            joined = "".join(pieces)
            self.assertIn("48,388.22万元", joined)
            for p in pieces:
                self.assertIsNone(
                    re.search(r"48,388\.\d\d$", p),
                    f"小数被拦腰切断：{p[-16:]!r}",
                )

    def test_paragraph_level_split(self):
        """段落优先：多段落长文优先在 \\n\\n 处分开。"""
        paras = "\n\n".join(f"第{i}段内容。" * 25 for i in range(4))
        pieces = chroma_kb._recursive_split(paras, 120, 20)
        self.assertGreaterEqual(len(pieces), 4)
        for p in pieces:
            self.assertTrue(p.startswith("第"), f"块从段落中间开始：{p[:10]!r}")

    def test_table_whole_kept(self):
        """整表不超过 size 时完整保留，绝不拆散。"""
        table = "| 列名 | 值 |\n| --- | --- |\n" + "\n".join(
            f"| 项目{i} | {i} |" for i in range(8)
        )
        self.assertEqual(chroma_kb._recursive_split(table, 400, 60), [table])

    def test_overlong_table_splits_by_row_with_header(self):
        """超长表格按行切分，每个续接子块携带表头+分隔行；数据行保持完整。"""
        header = "| 名称 | 金额 | 说明 |"
        sep = "| --- | --- | --- |"
        data_row = "| 招股项目{i} | 123456.78 | 备注：本行为测试用模拟数据，带较长的说明文字确保超长 |"
        table = "\n".join([header, sep] + [data_row.format(i=i) for i in range(40)])
        pieces = chroma_kb._recursive_split(table, 200, 30)
        self.assertGreater(len(pieces), 2)
        for p in pieces:
            self.assertTrue(p.startswith(header), f"续接块缺少表头：{p[:20]!r}")
            self.assertTrue("| --- |" in p, "续接块缺少分隔行")
            for line in p.split("\n")[2:]:
                if line.strip() and not line.startswith("| ---"):
                    self.assertTrue(line.startswith("| 招股项目"), f"数据行被截断：{line[:20]!r}")

    def test_oversize_single_row_chunk_bounded(self):
        """单行数据超长（header+row > size）时块长依然受控。"""
        header = "| 名称 | 金额 |"
        sep = "| --- | --- |"
        huge_row = "| 超长项目 | 1 | " + "备注说明文字" * 60  # 约 700 字，远超 size
        table = "\n".join([header, sep, huge_row, "| 正常项目 | 2 |"])
        pieces = chroma_kb._recursive_split(table, 200, 30)
        # 超长行走子句/字符降级切分，任何块都不应异常膨胀（允许少量表头余量）
        max_len = max(len(p) for p in pieces)
        self.assertLessEqual(max_len, 400, f"存在 {max_len} 字超长块")

    def test_mixed_text_and_table(self):
        """正文与表格混排时表格被识别为独立单元，正文按自然边界切分。"""
        text_part = "以下为项目明细情况说明。" * 30
        table = "| 名称 | 金额 |\n| --- | --- |\n" + "\n".join(
            f"| 项目{i} | {i} |" for i in range(4)
        )
        text = text_part + "\n" + table
        pieces = chroma_kb._recursive_split(text, 150, 20)
        self.assertTrue(
            any(table in p for p in pieces),
            "表格应完整保留在某个块中",
        )

    def test_text_and_table_packed_gets_newline(self):
        """短正文+小表格合并入同一块时，表头前必须有换行，不能粘连正文。"""
        text_part = "以下为明细：" * 6  # 36 字
        table = "| 列名 | 值 |\n| --- | --- |\n| A | 1 |"
        text = text_part + "\n" + table
        pieces = chroma_kb._recursive_split(text, 100, 20)
        self.assertEqual(len(pieces), 1)
        p = pieces[0]
        self.assertIn("\n| 列名 | 值 |", p, f"表头与正文粘连：{p!r}")

    def test_unpunctuated_fallback_no_content_loss(self):
        """超长无标点字符串走字符兜底：内容不丢失（含 overlap 重复在内块长受控）。"""
        text = "甲" * 250 + "乙" * 150
        size, overlap = 100, 10
        pieces = chroma_kb._recursive_split(text, size, overlap)
        self.assertGreater(len(pieces), 2)
        # 允许 overlap 重复：总长 = 原文长 + 相邻重叠量；首块应完整保留原文开头
        self.assertTrue(pieces[0].startswith("甲"))
        self.assertTrue(pieces[-1].endswith("乙"))
        for p in pieces:
            self.assertLessEqual(len(p), size + overlap, f"兜底块超长：{len(p)}")

    def test_char_fallback_keeps_overlap(self):
        """字符兜底滑窗相邻块必须存在 overlap 重叠字符，不再是 0 重叠。"""
        text = "甲乙丙丁" * 80  # 320 字符，无标点、无换行
        size, overlap = 100, 30
        pieces = chroma_kb._recursive_split(text, size, overlap)
        self.assertGreater(len(pieces), 1)
        for prev, cur in zip(pieces[:-1], pieces[1:]):
            overlap_found = any(
                prev[-k:] == cur[:k] for k in range(1, overlap + 1)
            )
            self.assertTrue(overlap_found, f"相邻兜底块无重叠：{prev[-10:]!r} vs {cur[:10]!r}")

    def test_natural_overlap_complete_prefix(self):
        """overlap 回溯以完整句为前缀，而非上一块尾部硬截。"""
        sent = "这一条完整句子用于测试自然边界。"
        text = sent * 20
        pieces = chroma_kb._recursive_split(text, 70, 25)
        self.assertGreater(len(pieces), 2)
        for cur in pieces[1:]:
            head = cur[: len(sent)]
            self.assertIn(head[:12], sent, f"overlap 前缀不是完整句开头：{head[:12]!r}")

    def test_content_preserved_within_tolerance(self):
        """除首尾空白与 overlap 重复外，切块不丢正文。"""
        body = "".join(f"第{i}条本条规定详述相关内容与要求。" for i in range(40))
        text = body
        pieces = chroma_kb._recursive_split(text, 160, 30)
        for i in range(40):
            sent = f"第{i}条本条规定详述相关内容与要求。"
            self.assertTrue(
                any(sent in p for p in pieces),
                f"句子丢失：{sent}",
            )


class TestChunkConfigOverride(unittest.TestCase):
    """切块参数的 环境变量 > workspace.yaml > 默认值 覆写与防御性钳制。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)

    def tearDown(self):
        self.tmp.cleanup()

    def _reload_config(self, extra_env: dict, yaml_text: str | None):
        tmp_path = Path(self.tmp.name)
        saved: dict[str, str | None] = {}
        keys = [
            "CHUNK_SIZE", "CHUNK_OVERLAP", "MIN_CHUNK_CHARS",
            "WORKSPACE_CONFIG", "STORAGE_DIR", "ENV_FILE", "KNOWLEDGE_BASE_DIR",
        ]
        for k in keys:
            saved[k] = os.environ.get(k)

        yaml_file = None
        if yaml_text is not None:
            yaml_file = tmp_path / "ws.yaml"
            yaml_file.write_text(textwrap.dedent(yaml_text), encoding="utf-8")
            os.environ["WORKSPACE_CONFIG"] = str(yaml_file)
        os.environ["STORAGE_DIR"] = str(tmp_path / "storage")
        os.environ["ENV_FILE"] = str(tmp_path / "nonexistent.env")
        for k, v in extra_env.items():
            os.environ[k] = v

        try:
            cfg = importlib.reload(sys.modules["config"]) if "config" in sys.modules else importlib.import_module("config")
            importlib.reload(importlib.import_module("core.storage.chroma_kb"))
            return cfg
        finally:
            for k, prev in saved.items():
                if prev is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = prev

    def test_env_override(self):
        cfg = self._reload_config({"CHUNK_SIZE": "600", "CHUNK_OVERLAP": "90"}, None)
        self.assertEqual(cfg.CHUNK_SIZE, 600)
        self.assertEqual(cfg.CHUNK_OVERLAP, 90)
        self.assertEqual(cfg.MIN_CHUNK_CHARS, 20)
        self.assertEqual(cfg.CHUNK_PROFILE, "r1:600:90:20")

    def test_yaml_override_and_env_priority(self):
        yaml_text = """
        name: "测试库"
        chunking:
          chunk_size: 800
          chunk_overlap: 120
          min_chunk_chars: 30
        """
        cfg = self._reload_config({}, yaml_text)
        self.assertEqual(cfg.CHUNK_SIZE, 800)
        self.assertEqual(cfg.CHUNK_OVERLAP, 120)
        self.assertEqual(cfg.MIN_CHUNK_CHARS, 30)

        cfg = self._reload_config({"CHUNK_SIZE": "700"}, yaml_text)
        self.assertEqual(cfg.CHUNK_SIZE, 700)
        self.assertEqual(cfg.CHUNK_OVERLAP, 120)

    def test_defensive_clamping(self):
        cfg = self._reload_config({"CHUNK_SIZE": "100", "CHUNK_OVERLAP": "700"}, None)
        self.assertEqual(cfg.CHUNK_SIZE, 100)
        self.assertEqual(cfg.CHUNK_OVERLAP, 50)

        cfg = self._reload_config({"CHUNK_SIZE": "10", "MIN_CHUNK_CHARS": "-5"}, None)
        self.assertEqual(cfg.CHUNK_SIZE, 64)
        self.assertEqual(cfg.MIN_CHUNK_CHARS, 1)

        cfg = self._reload_config({"CHUNK_SIZE": "128", "MIN_CHUNK_CHARS": "999"}, None)
        self.assertEqual(cfg.MIN_CHUNK_CHARS, 128)

    def test_invalid_values_fall_back_to_default(self):
        cfg = self._reload_config({"CHUNK_SIZE": "abc", "CHUNK_OVERLAP": "xyz"}, None)
        self.assertEqual(cfg.CHUNK_SIZE, 400)
        self.assertEqual(cfg.CHUNK_OVERLAP, 60)
        self.assertEqual(cfg.MIN_CHUNK_CHARS, 20)

    def test_profile_changes_with_params(self):
        cfg = self._reload_config({"CHUNK_SIZE": "512", "CHUNK_OVERLAP": "64"}, None)
        self.assertEqual(cfg.CHUNK_PROFILE, "r1:512:64:20")


# ==================== 【sync() 的 CHUNK_PROFILE 感知】 ====================

def _fake_embed_docs(texts: list[str]) -> list[list[float]]:
    return [[float(len(text) % 7), float(sum(ord(ch) for ch in text) % 13), 0.25] for text in texts]


def _fake_embed_query(text: str) -> list[float]:
    return [float(len(text) % 7), float(sum(ord(ch) for ch in text) % 13), 0.25]


def _stub_load_document(path: Path) -> list[dict]:
    return [{"section": "正文", "text": path.read_text(encoding="utf-8")}]


class TestSyncChunkProfile(unittest.TestCase):
    """ChromaDocumentStore.sync() 依据 chunk_profile 决定跳过或重切。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)

    def tearDown(self):
        self.tmp.cleanup()

    def _sync(self):
        tmp = Path(self.tmp.name)
        docs = tmp / "docs"
        docs.mkdir(parents=True, exist_ok=True)
        uploads = tmp / "uploads"
        chroma_dir = tmp / "chroma_db"
        doc = docs / "a.md"
        body = "本条规定适用于全部工作人员。" * 30  # 420 字，超过所有档位的最小块
        doc.write_text(body, encoding="utf-8")

        with patch.multiple(
            chroma_kb,
            DOCS_DIRS=[docs],
            UPLOAD_DIR=uploads,
            TABULAR_ENABLED=False,
            INDEX_TABLE_SCHEMA_TO_KB=False,
            INCLUDE_DIRS=[],
            EXCLUDE_PATTERNS=[],
            DOC_TEXT_EXTS={".md", ".txt"},
            SUPPORTED_EXTS={".md", ".txt"},
            ENABLE_RERANK=False,
        ), patch.object(chroma_kb, "load_document", _stub_load_document), \
             patch.object(chroma_kb, "embed_docs", _fake_embed_docs), \
             patch.object(chroma_kb, "embed_query", _fake_embed_query):
            store = chroma_kb.ChromaDocumentStore(chroma_dir=chroma_dir)
            return store, store.sync()

    def test_same_profile_skips_resync(self):
        """参数未变时二次 sync() 按 file_hash + profile 双重命中跳过。"""
        store, first = self._sync()
        self.assertEqual(first["updated_files"], 1)
        second = self._sync_again()
        self.assertEqual(second["updated_files"], 0)
        self.assertEqual(second["skipped_files"], 1)

    def _sync_again(self):
        # 重新进入同样的 patch 上下文再 sync 一次（store 状态在 chroma_db 目录中持久）
        return self._sync()[1]

    def test_profile_change_rechunks_and_cleans_tail_ids(self):
        """修改 CHUNK_PROFILE 后 sync() 自动重切，且旧的多余尾块 #c* 被清理。"""
        store, first = self._sync()
        n_first = first["total_chunks"]

        # 在持久化 patch 之外，直接用变化后的 CHUNK_SIZE 重建并 sync
        tmp = Path(self.tmp.name)
        docs = tmp / "docs"
        uploads = tmp / "uploads"
        chroma_dir = tmp / "chroma_db"

        with patch.multiple(
            chroma_kb,
            DOCS_DIRS=[docs],
            UPLOAD_DIR=uploads,
            TABULAR_ENABLED=False,
            INDEX_TABLE_SCHEMA_TO_KB=False,
            INCLUDE_DIRS=[],
            EXCLUDE_PATTERNS=[],
            DOC_TEXT_EXTS={".md", ".txt"},
            SUPPORTED_EXTS={".md", ".txt"},
            ENABLE_RERANK=False,
            CHUNK_SIZE=800,
            CHUNK_PROFILE="r1:800:60:20",
        ), patch.object(chroma_kb, "load_document", _stub_load_document), \
             patch.object(chroma_kb, "embed_docs", _fake_embed_docs), \
             patch.object(chroma_kb, "embed_query", _fake_embed_query):
            store2 = chroma_kb.ChromaDocumentStore(chroma_dir=chroma_dir)
            second = store2.sync()
            # profile 变化触发重切
            self.assertEqual(second["updated_files"], 1)
            col = store2._get_collection()
            metas = col.get(include=["metadatas"])["metadatas"]
            self.assertTrue(all(m.get("chunk_profile") == "r1:800:60:20" for m in metas))
            ids = col.get()["ids"]
            # 800/60 少于 400/60 的块数：旧尾块已被差集清理，无旧 profile 残留
            self.assertTrue(all(int(i.rsplit("#c", 1)[1]) < len(ids) for i in ids))


if __name__ == "__main__":
    unittest.main()

"""
模块3.5：多格式解析 loaders.py
统一把.md .txt .pdf .docx .xlsx .csv文件解析成标准章节列表：
[{"section":"章节名或页码","text":"正文内容"},...]
"""
import csv
import io
import logging
import re
from pathlib import Path
from config import MIN_CHUNK_CHARS

logger=logging.getLogger("rag_agent")

# markdown文件 与原版相同
_SKIP_MD_SECTIONS ={"相关","更新记录"}

def _read_text_fallback(path:Path) ->str:
    """优先用 UTF-8读取，失败的话返回至GB18030"""
    raw=path.read_bytes()
    for encoding in ("utf-8-sig","gb18030"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8",errors="replace")

def _strip_frontmatter(text: str) -> str:
    """去掉 Markdown 顶部的 YAML 属性块（--- ... ---）。"""
    if text.startswith("---"):
        parts = text.split("---", 2)
        if len(parts) == 3:
            return parts[2].strip()
    return text.strip()


def load_markdown(path: Path) -> list[dict]:
    body = _strip_frontmatter(_read_text_fallback(path))
    sections = re.split(r"(?m)^##\s+", body)

    result = []
    for idx, sec in enumerate(sections):
        sec = sec.strip()
        if not sec:
            continue
        if idx == 0:
            sec_title, sec_body = "概览", sec
        else:
            lines = sec.splitlines()
            sec_title = lines[0].strip()
            sec_body = "\n".join(lines[1:]).strip()

        if sec_title in _SKIP_MD_SECTIONS or len(sec_body) < MIN_CHUNK_CHARS:
            continue
        result.append({"section": sec_title, "text": sec_body})
    return result


def load_txt(path: Path) -> list[dict]:
    text = _read_text_fallback(path).strip()
    if len(text) < MIN_CHUNK_CHARS:
        return []
    # 纯文本没有标题，直接整篇交给下游 _slide_split 做滑动窗口切块
    return [{"section": "正文", "text": text}]

def load_pdf(path: Path) -> list[dict]:
    import fitz  # PyMuPDF

    result = []
    total_chars = 0
    with fitz.open(str(path)) as doc:
        page_count = len(doc)
        for page_num, page in enumerate(doc, start=1):
            text = page.get_text("text").strip()
            total_chars += len(text)
            if len(text) >= MIN_CHUNK_CHARS:
                result.append({"section": f"第 {page_num} 页", "text": text})

    if page_count > 0 and total_chars < MIN_CHUNK_CHARS:
        logger.warning(
            "pdf_possibly_scanned file=%s pages=%d chars=%d（疑似扫描版 PDF，纯文本提取为空）",
            path.name,
            page_count,
            total_chars,
        )
    return result

def _table_to_markdown(table) -> str:
    """把 Word 表格转成紧凑的 Markdown 表格文本。"""
    rows = []
    for row in table.rows:
        cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
        if any(cells):
            rows.append("| " + " | ".join(cells) + " |")
    if len(rows) >= 2:
        col_count = len(table.rows[0].cells)
        sep = "| " + " | ".join(["---"] * col_count) + " |"
        rows.insert(1, sep)
    return "\n".join(rows)


def load_docx(path: Path) -> list[dict]:
    from docx import Document
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    doc = Document(str(path))
    result = []
    current_section = "正文"
    buf: list[str] = []

    def _flush():
        content = "\n".join(buf).strip()
        if len(content) >= MIN_CHUNK_CHARS:
            result.append({"section": current_section, "text": content})
        buf.clear()

    for child in doc.element.body.iterchildren():
        if child.tag.endswith("}p"):
            para = Paragraph(child, doc)
            text = para.text.strip()
            if not text:
                continue
            style_name = (para.style.name or "").lower() if para.style else ""
            if "heading" in style_name or "标题" in style_name:
                _flush()
                current_section = text
            else:
                buf.append(text)
        elif child.tag.endswith("}tbl"):
            tbl_md = _table_to_markdown(Table(child, doc))
            if tbl_md:
                buf.append(tbl_md)

    _flush()
    return result

def _rows_to_sections(sheet_name: str, rows: list[list[str]], batch_size: int = 15) -> list[dict]:
    """把二维表格按 batch_size 行打包，每行展开为「列名: 值」并保留表头上下文。"""
    cleaned = [[str(c).strip() if c is not None else "" for c in r] for r in rows]
    cleaned = [r for r in cleaned if any(r)]
    if len(cleaned) < 2:
        return []

    headers = [h or f"列{i + 1}" for i, h in enumerate(cleaned[0])]
    data_rows = cleaned[1:]

    result = []
    for start in range(0, len(data_rows), batch_size):
        batch = data_rows[start : start + batch_size]
        lines = []
        for row in batch:
            pairs = [f"{h}: {v}" for h, v in zip(headers, row) if v]
            if pairs:
                lines.append(" | ".join(pairs))
        text = "\n".join(lines).strip()
        if len(text) >= MIN_CHUNK_CHARS:
            row_from = start + 2  # Excel 行号（第 1 行是表头）
            row_to = start + len(batch) + 1
            result.append({
                "section": f"{sheet_name}（第 {row_from}-{row_to} 行）",
                "text": text,
            })
    return result


def load_csv(path: Path) -> list[dict]:
    text = _read_text_fallback(path)
    rows = list(csv.reader(io.StringIO(text)))
    return _rows_to_sections("表格", rows)


def load_xlsx(path: Path) -> list[dict]:
    import openpyxl

    wb = openpyxl.load_workbook(str(path), read_only=True, data_only=True)
    result = []
    try:
        for sheet in wb.worksheets:
            rows = [list(r) for r in sheet.iter_rows(values_only=True)]
            result.extend(_rows_to_sections(sheet.title, rows))
    finally:
        wb.close()
    return result


# ==================== 统一路由入口 ====================
LOADERS = {
    ".md": load_markdown,
    ".txt": load_txt,
    ".pdf": load_pdf,
    ".docx": load_docx,
    ".csv": load_csv,
    ".xlsx": load_xlsx,
}


def load_document(path: Path) -> list[dict]:
    """根据文件后缀自动分发到对应解析器，返回统一的章节列表。"""
    loader = LOADERS.get(path.suffix.lower())
    if loader is None:
        return []
    return loader(path)
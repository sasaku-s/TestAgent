"""
【模块 3.6：多格式文档导出器 exporter.py】
把模型整理好的 Markdown 正文安全渲染并落盘为 .md / .docx / .pdf：
- 目录按 user_id 强隔离：data/users/<safe_user_id>/exports/
- 文件名清洗 + 时间戳防覆盖、防路径穿越
- .docx 复用 python-docx（支持标题、列表、表格、代码块与微软雅黑字体）
- .pdf 复用 PyMuPDF (fitz.Story) + 系统自带中文字体，自动流式分页
"""

import html
import re
from datetime import datetime
from pathlib import Path

from core import webswitch
from config import DATA_DIR, EXPORT_FONT_PATH

EXPORT_FORMATS = {"md", "docx", "pdf"}
MAX_EXPORT_CHARS = 30000


# ==================== 【块 1】安全路径、文件名清洗与列表查询 ====================
def user_export_dir(user_id: str) -> Path:
    """每个用户独立的导出目录，与 archive/ 同级，跨租户完全隔离。"""
    return DATA_DIR / "users" / webswitch._safe_user_id(user_id) / "exports"


def _safe_filename(title: str, ext: str) -> str:
    """过滤路径穿越和 Windows 非法文件名字符，前缀拼时间戳防覆盖。"""
    cleaned = re.sub(r'[\\/:*?"<>|\r\n]+', "_", title.strip())
    cleaned = cleaned.replace("..", "_").strip("._ ") or "导出文档"
    cleaned = cleaned[:40]
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{ts}_{cleaned}.{ext}"


def list_exports(user_id: str) -> list[Path]:
    """按修改时间倒序返回该用户的导出文件列表，供前端展示下载。"""
    exp_dir = user_export_dir(user_id)
    if not exp_dir.exists():
        return []
    files = [p for p in exp_dir.iterdir() if p.is_file() and p.suffix.lstrip(".").lower() in EXPORT_FORMATS]
    return sorted(files, key=lambda p: p.stat().st_mtime, reverse=True)


# ==================== 【块 2】渲染 Markdown 与 Word (.docx) ====================
def _write_md(path: Path, title: str, content: str) -> None:
    body = content.strip()
    if not body.startswith("# "):
        body = f"# {title}\n\n{body}"
    path.write_text(body + "\n", encoding="utf-8")


def _add_inline_runs(paragraph, text: str) -> None:
    """把行内 **粗体** 和 `行内代码` 简单拆成 Word Run 写入段落。"""
    pattern = re.compile(r"(\*\*.*?\*\*|`[^`]+`)")
    for part in pattern.split(text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            run = paragraph.add_run(part[2:-2])
            run.bold = True
        elif part.startswith("`") and part.endswith("`") and len(part) > 2:
            run = paragraph.add_run(part[1:-1])
            run.font.name = "Consolas"
        else:
            paragraph.add_run(part)


def _flush_md_table(doc, table_lines: list[str]) -> None:
    """把连续的 Markdown 表格行渲染成真正的 Word 表格。"""
    rows = []
    for line in table_lines:
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if all(re.fullmatch(r":?-{2,}:?", c or "") for c in cells):
            continue
        rows.append(cells)
    if not rows:
        return

    col_count = max(len(r) for r in rows)
    table = doc.add_table(rows=len(rows), cols=col_count)
    table.style = "Table Grid"
    for r_idx, row in enumerate(rows):
        for c_idx in range(col_count):
            val = row[c_idx] if c_idx < len(row) else ""
            cell = table.cell(r_idx, c_idx)
            cell.text = val
            if r_idx == 0:
                for p in cell.paragraphs:
                    for run in p.runs:
                        run.bold = True


def _write_docx(path: Path, title: str, content: str) -> None:
    from docx import Document
    from docx.oxml.ns import qn
    from docx.shared import Pt

    doc = Document()

    normal = doc.styles["Normal"]
    normal.font.name = "Microsoft YaHei"
    normal.font.size = Pt(10.5)
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")

    doc.add_heading(title, level=0)

    lines = content.splitlines()
    in_code = False
    code_buf: list[str] = []
    table_buf: list[str] = []

    def _flush_table():
        if table_buf:
            _flush_md_table(doc, table_buf)
            table_buf.clear()

    def _flush_code():
        if code_buf:
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Pt(16)
            run = p.add_run("\n".join(code_buf))
            run.font.name = "Consolas"
            run.font.size = Pt(9.5)
            code_buf.clear()

    for raw_line in lines:
        stripped = raw_line.strip()

        if stripped.startswith("```"):
            _flush_table()
            if in_code:
                _flush_code()
                in_code = False
            else:
                in_code = True
            continue
        if in_code:
            code_buf.append(raw_line)
            continue

        if stripped.startswith("|") and stripped.endswith("|") and "|" in stripped[1:-1]:
            table_buf.append(stripped)
            continue
        _flush_table()

        if not stripped:
            continue

        m_head = re.match(r"^(#{1,4})\s+(.*)", stripped)
        if m_head:
            level = min(len(m_head.group(1)), 4)
            doc.add_heading(m_head.group(2).strip(), level=level)
            continue

        m_ul = re.match(r"^[-*+]\s+(.*)", stripped)
        if m_ul:
            p = doc.add_paragraph(style="List Bullet")
            _add_inline_runs(p, m_ul.group(1))
            continue

        m_ol = re.match(r"^\d+\.\s+(.*)", stripped)
        if m_ol:
            p = doc.add_paragraph(style="List Number")
            _add_inline_runs(p, m_ol.group(1))
            continue

        p = doc.add_paragraph()
        _add_inline_runs(p, stripped)

    _flush_table()
    _flush_code()
    doc.save(str(path))


# ==================== 【块 3】渲染 PDF（PyMuPDF Story + 系统自带中文字体） ====================
def _find_cjk_font() -> tuple[Path | None, str | None]:
    """查找中文字体目录与文件名（优先 EXPORT_FONT_PATH，再探测 Windows / macOS / Linux）。"""
    if EXPORT_FONT_PATH:
        explicit = Path(EXPORT_FONT_PATH).expanduser()
        if explicit.is_file():
            return explicit.parent, explicit.name

    candidates = [
        (Path("C:/Windows/Fonts"), ["msyh.ttc", "simhei.ttf", "simsun.ttc"]),
        (Path("/System/Library/Fonts"), ["PingFang.ttc", "STHeiti Light.ttc"]),
        (Path("/System/Library/Fonts/Supplemental"), ["Songti.ttc", "Arial Unicode.ttf"]),
        (Path("/Library/Fonts"), ["Arial Unicode.ttf"]),
        (Path("/usr/share/fonts"), ["NotoSansCJK-Regular.ttc", "wqy-zenhei.ttc"]),
        (Path("/usr/share/fonts/opentype/noto"), ["NotoSansCJK-Regular.ttc"]),
        (Path("/usr/share/fonts/truetype/wqy"), ["wqy-zenhei.ttc"]),
    ]
    for folder, names in candidates:
        if not folder.exists():
            continue
        for name in names:
            if (folder / name).exists():
                return folder, name
    return None, None


def _write_pdf(path: Path, title: str, content: str) -> None:
    import fitz
    import markdown

    body_html = markdown.markdown(content, extensions=["tables", "fenced_code"])
    font_dir, font_file = _find_cjk_font()

    font_face = (
        f'@font-face {{ font-family: "CJK"; src: url("{font_file}"); }}'
        if font_file
        else ""
    )
    css = f"""
    {font_face}
    body {{ font-family: "CJK", sans-serif; font-size: 10.5pt; line-height: 1.65; color: #222; }}
    h1 {{ font-size: 18pt; border-bottom: 1px solid #ddd; padding-bottom: 6px; margin-top: 0; }}
    h2 {{ font-size: 14pt; margin-top: 16px; color: #1a1a1a; }}
    h3 {{ font-size: 12pt; margin-top: 12px; }}
    table {{ border-collapse: collapse; width: 100%; margin: 10px 0; font-size: 9.5pt; }}
    th, td {{ border: 1px solid #bbb; padding: 5px 8px; text-align: left; }}
    th {{ background-color: #f2f4f7; }}
    pre {{ background-color: #f6f8fa; padding: 8px; border-radius: 4px; font-size: 9pt; white-space: pre-wrap; }}
    code {{ background-color: #f2f4f7; padding: 1px 4px; font-size: 9.5pt; }}
    blockquote {{ border-left: 3px solid #999; margin: 8px 0; padding-left: 10px; color: #555; }}
    """

    full_html = f"<h1>{html.escape(title)}</h1>\n{body_html}"
    archive = fitz.Archive(str(font_dir)) if font_dir else None
    story = fitz.Story(html=full_html, user_css=css, archive=archive)

    mediabox = fitz.paper_rect("a4")
    where = mediabox + (48, 48, -48, -48)

    writer = fitz.DocumentWriter(str(path))
    try:
        more = True
        while more:
            dev = writer.begin_page(mediabox)
            more, _ = story.place(where)
            story.draw(dev)
            writer.end_page()
    finally:
        writer.close()


# ==================== 【块 4】统一对外入口 ====================
_WRITERS = {
    "md": _write_md,
    "docx": _write_docx,
    "pdf": _write_pdf,
}


def export_document(user_id: str, title: str, content: str, fmt: str = "docx") -> dict:
    """校验参数后把 Markdown 正文导出为指定格式，返回给工具的摘要字典（不暴露绝对路径）。"""
    fmt_clean = fmt.strip().lower().lstrip(".")
    if fmt_clean not in EXPORT_FORMATS:
        raise ValueError(f"不支持的导出格式：{fmt}，仅支持 {', '.join(sorted(EXPORT_FORMATS))}")

    text = (content or "").strip()
    if not text:
        raise ValueError("导出正文不能为空。")
    if len(text) > MAX_EXPORT_CHARS:
        raise ValueError(f"导出正文过长（{len(text)} 字），单次上限 {MAX_EXPORT_CHARS} 字。")

    exp_dir = user_export_dir(user_id)
    exp_dir.mkdir(parents=True, exist_ok=True)

    filename = _safe_filename(title or "总结文档", fmt_clean)
    target = exp_dir / filename
    _WRITERS[fmt_clean](target, title or "总结文档", text)

    return {
        "filename": filename,
        "format": fmt_clean,
        "chars": len(text),
    }

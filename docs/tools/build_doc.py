"""Сборка документа из Markdown в DOCX и PDF.

Использование:
    python docs/tools/build_doc.py docs/src/01_proposal.md docs/01_Proposal

Создаёт <out>.docx (python-docx) и <out>.pdf (печать HTML через Edge/Chrome headless),
а также PNG-превью страниц в docs/_preview/ для визуальной проверки.
Оформление: Times New Roman 14 pt, интервал 1,15, поля 3 / 1,5 / 2 / 2 см.
"""
from __future__ import annotations

import html
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from markdown_it import MarkdownIt

FONT = "Times New Roman"
BODY_PT = 14
TABLE_PT = 12
CODE_PT = 10.5
TEXT_WIDTH_CM = 21.0 - 3.0 - 1.5

BROWSERS = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
]

TITLE_HEAD = [
    "МИНИСТЕРСТВО ВЫСШЕГО ОБРАЗОВАНИЯ, НАУКИ И ИННОВАЦИЙ",
    "РЕСПУБЛИКИ УЗБЕКИСТАН",
    "ТАШКЕНТСКИЙ УНИВЕРСИТЕТ ИНФОРМАЦИОННЫХ ТЕХНОЛОГИЙ",
    "ИМЕНИ МУХАММАДА АЛЬ-ХОРЕЗМИ",
]
TITLE_AUTHOR = [
    "Выполнил: магистрант 1 курса",
    "Эрназаров Бахром Азизович",
    "Группа: 203-26 KIr",
]
TITLE_CITY = "Ташкент-2026"


# ----------------------------------------------------------------------------
# Разбор исходника
# ----------------------------------------------------------------------------
def split_front_matter(text: str) -> tuple[dict, str]:
    meta: dict[str, str] = {}
    if text.startswith("---"):
        _, fm, body = text.split("---", 2)
        for line in fm.strip().splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                meta[k.strip()] = v.strip()
        return meta, body.lstrip("\n")
    return meta, text


def parse(md_text: str):
    md = MarkdownIt("commonmark").enable("table")
    return md.parse(md_text)


# ----------------------------------------------------------------------------
# DOCX
# ----------------------------------------------------------------------------
def _set_font(run, size=BODY_PT, bold=None, italic=None, mono=False):
    name = "Consolas" if mono else FONT
    run.font.name = name
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rfonts.set(qn(attr), name)
    run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    run.font.color.rgb = RGBColor(0, 0, 0)


def _fmt(par, align=WD_ALIGN_PARAGRAPH.JUSTIFY, indent=True, before=0, after=0, spacing=1.15,
         keep_next=False):
    pf = par.paragraph_format
    pf.alignment = align
    pf.first_line_indent = Cm(1.25) if indent else Cm(0)
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    pf.line_spacing = spacing
    pf.keep_with_next = keep_next


def _inline(par, children, size=BODY_PT, base_bold=False, base_italic=False):
    bold, italic = base_bold, base_italic
    for ch in children or []:
        t = ch.type
        if t == "text":
            _set_font(par.add_run(ch.content), size, bold, italic)
        elif t == "code_inline":
            _set_font(par.add_run(ch.content), size - 1.5, bold, italic, mono=True)
        elif t == "strong_open":
            bold = True
        elif t == "strong_close":
            bold = base_bold
        elif t == "em_open":
            italic = True
        elif t == "em_close":
            italic = base_italic
        elif t in ("softbreak", "hardbreak"):
            _set_font(par.add_run(" "), size, bold, italic)
        elif t == "link_open" or t == "link_close":
            continue


def _plain(children) -> str:
    return "".join(c.content for c in (children or []) if c.type in ("text", "code_inline"))


def _shade(cell, color="E7EEF7"):
    tcpr = cell._element.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), color)
    tcpr.append(shd)


def _page_number_footer(section, skip_first: bool):
    section.different_first_page_header_footer = skip_first
    par = section.footer.paragraphs[0]
    par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = par.add_run()
    for kind, text in (("begin", None), (None, "PAGE"), ("end", None)):
        if kind:
            el = OxmlElement("w:fldChar")
            el.set(qn("w:fldCharType"), kind)
        else:
            el = OxmlElement("w:instrText")
            el.set(qn("xml:space"), "preserve")
            el.text = text
        run._element.append(el)
    _set_font(run, 12)


def _title_page_docx(doc, meta):
    for line in TITLE_HEAD:
        p = doc.add_paragraph()
        _fmt(p, WD_ALIGN_PARAGRAPH.CENTER, indent=False)
        _set_font(p.add_run(line), 13, bold=True)
    for _ in range(6):
        _fmt(doc.add_paragraph(), indent=False)
    p = doc.add_paragraph()
    _fmt(p, WD_ALIGN_PARAGRAPH.CENTER, indent=False, after=10)
    _set_font(p.add_run(meta.get("doctype", "")), 18, bold=True)
    p = doc.add_paragraph()
    _fmt(p, WD_ALIGN_PARAGRAPH.CENTER, indent=False, after=10)
    _set_font(p.add_run(meta.get("course", "")), 13)
    p = doc.add_paragraph()
    _fmt(p, WD_ALIGN_PARAGRAPH.CENTER, indent=False)
    _set_font(p.add_run(meta.get("title", "")), 14, bold=True)
    for _ in range(7):
        _fmt(doc.add_paragraph(), indent=False)
    for line in TITLE_AUTHOR:
        p = doc.add_paragraph()
        _fmt(p, WD_ALIGN_PARAGRAPH.RIGHT, indent=False)
        _set_font(p.add_run(line), 14)
    for _ in range(8):
        _fmt(doc.add_paragraph(), indent=False)
    p = doc.add_paragraph()
    _fmt(p, WD_ALIGN_PARAGRAPH.CENTER, indent=False)
    _set_font(p.add_run(TITLE_CITY), 14, bold=True)
    p.add_run().add_break(WD_BREAK.PAGE)


def build_docx(tokens, meta, out: Path, src_dir: Path):
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    sec.left_margin, sec.right_margin = Cm(3.0), Cm(1.5)
    sec.top_margin, sec.bottom_margin = Cm(2.0), Cm(2.0)
    normal = doc.styles["Normal"]
    normal.font.name = FONT
    normal.font.size = Pt(BODY_PT)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)

    has_title = meta.get("titlepage", "false").lower() == "true"
    if has_title:
        _title_page_docx(doc, meta)
    _page_number_footer(sec, skip_first=has_title)

    i = 0
    list_stack: list[dict] = []
    while i < len(tokens):
        tok = tokens[i]
        t = tok.type
        if t == "heading_open":
            level = int(tok.tag[1])
            inline = tokens[i + 1]
            p = doc.add_paragraph()
            if level == 1:
                _fmt(p, WD_ALIGN_PARAGRAPH.CENTER, indent=False, before=0, after=8, keep_next=True)
                _inline(p, inline.children, 14, base_bold=True)
            elif level == 2:
                _fmt(p, WD_ALIGN_PARAGRAPH.LEFT, indent=False, before=10, after=4, keep_next=True)
                _inline(p, inline.children, 14, base_bold=True)
            else:
                _fmt(p, WD_ALIGN_PARAGRAPH.LEFT, indent=False, before=6, after=2, keep_next=True)
                _inline(p, inline.children, 14, base_bold=True, base_italic=True)
            i += 3
            continue
        if t in ("bullet_list_open", "ordered_list_open"):
            list_stack.append({"ordered": t.startswith("ordered"), "n": 0})
            i += 1
            continue
        if t in ("bullet_list_close", "ordered_list_close"):
            list_stack.pop()
            i += 1
            continue
        if t == "list_item_open":
            list_stack[-1]["n"] += 1
            i += 1
            continue
        if t == "paragraph_open":
            inline = tokens[i + 1]
            kids = inline.children or []
            imgs = [c for c in kids if c.type == "image"]
            if imgs:
                img = imgs[0]
                path = (src_dir / img.attrs["src"]).resolve()
                p = doc.add_paragraph()
                _fmt(p, WD_ALIGN_PARAGRAPH.CENTER, indent=False, before=4, after=2, keep_next=True)
                width = float(img.attrs.get("title") or 0) or TEXT_WIDTH_CM
                p.add_run().add_picture(str(path), width=Cm(min(width, TEXT_WIDTH_CM)))
            elif list_stack:
                cur = list_stack[-1]
                p = doc.add_paragraph()
                _fmt(p, WD_ALIGN_PARAGRAPH.JUSTIFY, indent=False)
                p.paragraph_format.left_indent = Cm(1.25)
                p.paragraph_format.first_line_indent = Cm(-0.6)
                marker = f"{cur['n']}) " if cur["ordered"] else "– "
                _set_font(p.add_run(marker), BODY_PT)
                _inline(p, kids)
            else:
                text = _plain(kids)
                p = doc.add_paragraph()
                if text.startswith("Рисунок "):
                    _fmt(p, WD_ALIGN_PARAGRAPH.CENTER, indent=False, after=6)
                    _inline(p, kids, 12, base_italic=True)
                elif text.startswith("Таблица "):
                    _fmt(p, WD_ALIGN_PARAGRAPH.LEFT, indent=False, before=6, after=2, keep_next=True)
                    _inline(p, kids, 12, base_italic=True)
                else:
                    _fmt(p)
                    _inline(p, kids)
            i += 3
            continue
        if t == "fence" or t == "code_block":
            for line in tok.content.rstrip("\n").split("\n"):
                p = doc.add_paragraph()
                _fmt(p, WD_ALIGN_PARAGRAPH.LEFT, indent=False, spacing=1.0)
                p.paragraph_format.left_indent = Cm(0.5)
                _set_font(p.add_run(line or " "), CODE_PT, mono=True)
            i += 1
            continue
        if t == "table_open":
            rows: list[list] = []
            j = i + 1
            while tokens[j].type != "table_close":
                if tokens[j].type == "tr_open":
                    rows.append([])
                elif tokens[j].type == "inline":
                    rows[-1].append(tokens[j].children)
                j += 1
            ncols = max(len(r) for r in rows)
            table = doc.add_table(rows=len(rows), cols=ncols)
            table.style = "Table Grid"
            table.alignment = WD_TABLE_ALIGNMENT.CENTER
            for r, row in enumerate(rows):
                for c, kids in enumerate(row):
                    cell = table.cell(r, c)
                    p = cell.paragraphs[0]
                    _fmt(p, WD_ALIGN_PARAGRAPH.LEFT, indent=False, spacing=1.0)
                    _inline(p, kids, TABLE_PT, base_bold=(r == 0))
                    if r == 0:
                        _shade(cell)
            spacer = doc.add_paragraph()
            _fmt(spacer, indent=False, spacing=1.0)
            _set_font(spacer.add_run(" "), 6)
            i = j + 1
            continue
        i += 1
    doc.save(out)


# ----------------------------------------------------------------------------
# HTML → PDF
# ----------------------------------------------------------------------------
CSS = """
@page { size: A4; margin: 2cm 1.5cm 2cm 3cm; }
* { box-sizing: border-box; }
body { font-family: 'Times New Roman', serif; font-size: 14pt; line-height: 1.32; color: #000; margin: 0; }
p { margin: 0; text-align: justify; text-indent: 1.25cm; }
h1 { font-size: 14pt; text-align: center; margin: 0 0 8pt; break-after: avoid; }
h2 { font-size: 14pt; margin: 10pt 0 4pt; break-after: avoid; }
h3 { font-size: 14pt; font-style: italic; margin: 6pt 0 2pt; break-after: avoid; }
ul, ol { margin: 0; padding: 0; list-style: none; }
li { margin-left: 1.25cm; text-indent: -0.6cm; text-align: justify; }
li p { display: inline; text-indent: 0; }
ul > li::before { content: '– '; }
ol { counter-reset: n; }
ol > li { counter-increment: n; }
ol > li::before { content: counter(n) ') '; }
table { border-collapse: collapse; margin: 0 auto 6pt; font-size: 12pt; line-height: 1.15; width: 100%; }
th, td { border: 1px solid #000; padding: 2pt 5pt; text-align: left; vertical-align: top; }
th { background: #E7EEF7; }
td p, th p { text-indent: 0; text-align: left; }
code { font-family: Consolas, monospace; font-size: 0.9em; }
pre { font-family: Consolas, monospace; font-size: 10.5pt; line-height: 1.15; margin: 4pt 0 4pt 0.5cm; white-space: pre-wrap; }
p.fig { text-align: center; text-indent: 0; margin: 4pt 0 2pt; break-after: avoid; }
p.fig img { max-width: 100%; }
p.cap { text-align: center; text-indent: 0; font-size: 12pt; font-style: italic; margin-bottom: 6pt; }
p.tcap { text-align: left; text-indent: 0; font-size: 12pt; font-style: italic; margin: 6pt 0 2pt; break-after: avoid; }
.tp { text-align: center; text-indent: 0; }
.tp-page { height: 25.6cm; display: flex; flex-direction: column; justify-content: space-between; break-after: page; }
.tp-right { text-align: right; text-indent: 0; }
"""


def build_html(md_text: str, meta, src_dir: Path) -> str:
    md = MarkdownIt("commonmark").enable("table")
    body = md.render(md_text)
    # подписи к рисункам/таблицам и картинки
    out_lines = []
    for line in body.split("\n"):
        if line.startswith("<p><img"):
            line = line.replace("<p>", '<p class="fig">', 1)
        elif line.startswith("<p>Рисунок "):
            line = line.replace("<p>", '<p class="cap">', 1)
        elif line.startswith("<p>Таблица "):
            line = line.replace("<p>", '<p class="tcap">', 1)
        out_lines.append(line)
    body = "\n".join(out_lines)
    # ширина рисунков из title="NN" (см)
    import re

    def _img(m):
        src, width = m.group(1), m.group(3)
        uri = (src_dir / src).resolve().as_uri()
        w = float(width) if width else TEXT_WIDTH_CM
        return f'<img src="{uri}" style="width:{min(w, TEXT_WIDTH_CM)}cm">'

    body = re.sub(r'<img src="([^"]+)" alt="[^"]*"( title="([^"]*)")? ?/?>', _img, body)
    title = ""
    if meta.get("titlepage", "false").lower() == "true":
        head = "".join(f'<p class="tp" style="font-size:13pt"><b>{html.escape(x)}</b></p>' for x in TITLE_HEAD)
        mid = (
            f'<p class="tp" style="font-size:18pt;margin-bottom:10pt"><b>{html.escape(meta.get("doctype", ""))}</b></p>'
            f'<p class="tp" style="font-size:13pt;margin-bottom:10pt">{html.escape(meta.get("course", ""))}</p>'
            f'<p class="tp"><b>{html.escape(meta.get("title", ""))}</b></p>'
        )
        auth = "".join(f'<p class="tp-right">{html.escape(x)}</p>' for x in TITLE_AUTHOR)
        title = (
            f'<div class="tp-page"><div>{head}</div><div>{mid}</div><div>{auth}</div>'
            f'<p class="tp"><b>{TITLE_CITY}</b></p></div>'
        )
    return (
        f'<!DOCTYPE html><html lang="ru"><head><meta charset="utf-8"><style>{CSS}</style></head>'
        f"<body>{title}{body}</body></html>"
    )


def html_to_pdf(html_text: str, pdf: Path):
    browser = next((b for b in BROWSERS if Path(b).exists()), None)
    if not browser:
        raise RuntimeError("Не найден Edge/Chrome для печати PDF")
    tmp = Path(tempfile.mkdtemp(prefix="docbuild_"))
    try:
        src = tmp / "doc.html"
        src.write_text(html_text, encoding="utf-8")
        subprocess.run(
            [browser, "--headless", "--disable-gpu", "--no-pdf-header-footer",
             f"--user-data-dir={tmp / 'profile'}", f"--print-to-pdf={pdf}", src.as_uri()],
            check=True, capture_output=True, timeout=120,
        )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def preview(pdf: Path, out_dir: Path) -> int:
    import fitz  # PyMuPDF

    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob(f"{pdf.stem}-*.png"):
        old.unlink()
    with fitz.open(pdf) as d:
        for n, page in enumerate(d, 1):
            page.get_pixmap(dpi=70).save(out_dir / f"{pdf.stem}-{n:02d}.png")
        return d.page_count


def main():
    src = Path(sys.argv[1]).resolve()
    out = Path(sys.argv[2]).resolve()
    meta, body = split_front_matter(src.read_text(encoding="utf-8"))
    build_docx(parse(body), meta, out.with_suffix(".docx"), src.parent)
    pdf = out.with_suffix(".pdf")
    html_to_pdf(build_html(body, meta, src.parent), pdf)
    pages = preview(pdf, out.parent / "_preview")
    words = len(body.split())
    print(f"{out.name}: {pages} стр. (PDF), {words} слов")


if __name__ == "__main__":
    main()

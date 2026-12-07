"""Мини-библиотека слайдов: одно описание -> PPTX (python-pptx) и HTML/PDF-превью.

Слайд описывается абсолютными блоками в дюймах. Превью печатается тем же
браузером, что и документы, тем же шрифтом (Arial), поэтому переполнение
текста видно до открытия файла в PowerPoint.
"""
from __future__ import annotations

import html
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

W, H = 13.333, 7.5
FONT = "Arial"
LINE = 1.18  # межстрочный интервал Arial в PowerPoint при одинарном интервале

BROWSERS = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
]


@dataclass
class Para:
    text: str
    size: float = 16
    bold: bool = False
    color: str = "1F2933"
    bullet: bool = False
    space_after: float = 6
    italic: bool = False


@dataclass
class Slide:
    bg: str = "FFFFFF"
    items: list = field(default_factory=list)
    notes: str = ""

    def rect(self, x, y, w, h, fill, radius=0.0, line=None):
        self.items.append(("rect", x, y, w, h, fill, radius, line))
        return self

    def text(self, x, y, w, h, paras, align="left", valign="top"):
        if isinstance(paras, str):
            paras = [Para(paras)]
        elif isinstance(paras, Para):
            paras = [paras]
        self.items.append(("text", x, y, w, h, paras, align, valign))
        return self

    def image(self, path, x, y, w, h):
        """Вписать изображение в рамку с сохранением пропорций, по центру."""
        with Image.open(path) as im:
            iw, ih = im.size
        scale = min(w / iw, h / ih)
        rw, rh = iw * scale, ih * scale
        self.items.append(("image", str(path), x + (w - rw) / 2, y + (h - rh) / 2, rw, rh))
        return self


def _rgb(hex_color: str) -> RGBColor:
    return RGBColor.from_string(hex_color)


def to_pptx(slides: list[Slide], out: Path) -> None:
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(W), Inches(H)
    blank = prs.slide_layouts[6]
    for s in slides:
        slide = prs.slides.add_slide(blank)
        slide.background.fill.solid()
        slide.background.fill.fore_color.rgb = _rgb(s.bg)
        for item in s.items:
            kind = item[0]
            if kind == "rect":
                _, x, y, w, h, fill, radius, line = item
                shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
                shp = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
                if radius:
                    shp.adjustments[0] = min(radius / min(w, h), 0.5)
                shp.fill.solid()
                shp.fill.fore_color.rgb = _rgb(fill)
                if line:
                    shp.line.color.rgb = _rgb(line)
                    shp.line.width = Pt(0.75)
                else:
                    shp.line.fill.background()
                shp.shadow.inherit = False
            elif kind == "text":
                _, x, y, w, h, paras, align, valign = item
                tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
                tf = tb.text_frame
                tf.word_wrap = True
                tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
                tf.vertical_anchor = {"top": MSO_ANCHOR.TOP, "middle": MSO_ANCHOR.MIDDLE,
                                      "bottom": MSO_ANCHOR.BOTTOM}[valign]
                for k, p in enumerate(paras):
                    par = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
                    par.alignment = {"left": PP_ALIGN.LEFT, "center": PP_ALIGN.CENTER,
                                     "right": PP_ALIGN.RIGHT}[align]
                    par.space_after = Pt(p.space_after)
                    run = par.add_run()
                    run.text = ("•  " if p.bullet else "") + p.text
                    run.font.name = FONT
                    run.font.size = Pt(p.size)
                    run.font.bold = p.bold
                    run.font.italic = p.italic
                    run.font.color.rgb = _rgb(p.color)
            elif kind == "image":
                _, path, x, y, w, h = item
                slide.shapes.add_picture(path, Inches(x), Inches(y), Inches(w), Inches(h))
        if s.notes:
            slide.notes_slide.notes_text_frame.text = s.notes
    prs.save(out)


def to_html(slides: list[Slide]) -> str:
    parts = [
        '<!DOCTYPE html><html lang="ru"><head><meta charset="utf-8"><style>'
        f"@page {{ size: {W}in {H}in; margin: 0; }} body {{ margin:0; font-family:{FONT},sans-serif; }}"
        f".s {{ position:relative; width:{W}in; height:{H}in; overflow:hidden; break-after:page; }}"
        ".b { position:absolute; } .t { display:flex; flex-direction:column; }"
        f".t p {{ margin:0; line-height:{LINE}; }}"
        "</style></head><body>"
    ]
    for s in slides:
        parts.append(f'<div class="s" style="background:#{s.bg}">')
        for item in s.items:
            kind = item[0]
            if kind == "rect":
                _, x, y, w, h, fill, radius, line = item
                border = f"border:1px solid #{line};box-sizing:border-box;" if line else ""
                parts.append(f'<div class="b" style="left:{x}in;top:{y}in;width:{w}in;height:{h}in;'
                             f'background:#{fill};border-radius:{radius}in;{border}"></div>')
            elif kind == "text":
                _, x, y, w, h, paras, align, valign = item
                justify = {"top": "flex-start", "middle": "center", "bottom": "flex-end"}[valign]
                body = "".join(
                    f'<p style="font-size:{p.size}pt;font-weight:{700 if p.bold else 400};color:#{p.color};'
                    f'font-style:{"italic" if p.italic else "normal"};margin-bottom:{p.space_after}pt">'
                    f'{"•&nbsp;&nbsp;" if p.bullet else ""}{html.escape(p.text)}</p>' for p in paras)
                parts.append(f'<div class="b t" style="left:{x}in;top:{y}in;width:{w}in;height:{h}in;'
                             f'text-align:{align};justify-content:{justify}">{body}</div>')
            elif kind == "image":
                _, path, x, y, w, h = item
                parts.append(f'<img class="b" src="{Path(path).resolve().as_uri()}" '
                             f'style="left:{x}in;top:{y}in;width:{w}in;height:{h}in">')
        parts.append("</div>")
    parts.append("</body></html>")
    return "".join(parts)


def preview(slides: list[Slide], pdf: Path, png_dir: Path) -> int:
    import fitz

    browser = next(b for b in BROWSERS if Path(b).exists())
    tmp = Path(tempfile.mkdtemp(prefix="slides_"))
    try:
        src = tmp / "deck.html"
        src.write_text(to_html(slides), encoding="utf-8")
        subprocess.run([browser, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                        f"--user-data-dir={tmp / 'profile'}", f"--print-to-pdf={pdf}", src.as_uri()],
                       check=True, capture_output=True, timeout=180)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    png_dir.mkdir(parents=True, exist_ok=True)
    for old in png_dir.glob("slide-*.png"):
        old.unlink()
    with fitz.open(pdf) as d:
        for n, page in enumerate(d, 1):
            page.get_pixmap(dpi=60).save(png_dir / f"slide-{n:02d}.png")
        return d.page_count

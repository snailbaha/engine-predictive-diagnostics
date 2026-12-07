"""Сборка файлов для сдачи: единый PDF и ZIP-архив документов.

    python docs/tools/make_submission.py
Результат — в каталоге submission/.
"""
from __future__ import annotations

import subprocess
import sys
import zipfile
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
OUT = ROOT / "submission"
NAME = "Проектное_задание_Эрназаров_Б.А"
PARTS = ["00_Submission_Cover", "01_Proposal", "02_Literature_Review", "03_System_Design", "04_Final_Report",
         "05_Presentation"]
BOOKMARKS = ["Состав работы", "1. Предложение по проекту", "2. Обзор литературы", "3. Проектная документация",
             "4. Итоговый отчёт", "5. Презентация"]


def main() -> None:
    OUT.mkdir(exist_ok=True)
    subprocess.run([sys.executable, "-X", "utf8", "-W", "ignore", str(DOCS / "tools" / "build_doc.py"),
                    str(DOCS / "src" / "00_submission_cover.md"), str(DOCS / "00_Submission_Cover")], check=True)
    merged = pymupdf.open()
    toc = []
    for part, title in zip(PARTS, BOOKMARKS, strict=True):
        with pymupdf.open(DOCS / f"{part}.pdf") as src:
            toc.append([1, title, merged.page_count + 1])
            merged.insert_pdf(src)
    merged.set_toc(toc)
    merged.set_metadata({"title": "Проектное задание: предиктивная диагностика двигателя", "author": "Эрназаров Б. А."})
    pdf = OUT / f"{NAME}.pdf"
    merged.save(pdf, garbage=4, deflate=True)
    pages = merged.page_count
    merged.close()

    archive = OUT / f"{NAME}.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        z.write(pdf, pdf.name)
        for part in PARTS[1:]:
            for ext in (".docx", ".pptx"):
                f = DOCS / f"{part}{ext}"
                if f.exists():
                    z.write(f, f"документы/{f.name}")
        z.writestr("ССЫЛКА_НА_КОД.txt", "Репозиторий с кодом, моделями и результатами:\n"
                                         "https://github.com/snailbaha/engine-predictive-diagnostics\n")
    for f in (pdf, archive):
        print(f"{f.name}: {f.stat().st_size / 1e6:.1f} МБ" + (f", {pages} стр." if f == pdf else ""))


if __name__ == "__main__":
    main()

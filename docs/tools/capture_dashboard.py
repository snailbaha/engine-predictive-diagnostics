"""Скриншот и анимация веб-панели для README.

Требует запущенного сервиса на http://127.0.0.1:8000 (run_demo.bat).
    python docs/tools/capture_dashboard.py
Создаёт docs/img/dashboard.png и docs/img/dashboard.gif.
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
IMG = ROOT / "docs" / "img"
URL = "http://127.0.0.1:8000/"
BROWSERS = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
]
SIZE = (1920, 900)   # широкий экран: панель целиком, без прокрутки
FRAMES = [  # сценарий анимации: параметры запроса
    "fault=normal&regime=highway",
    "fault=overheating&regime=highway&severity=0.8",
    "fault=low_oil_pressure&regime=city&severity=0.8",
    "fault=misfire&regime=city&severity=0.8",
    "fault=thermostat_stuck_open&regime=highway&severity=0.9",
]


def shot(browser: str, query: str, out: Path, profile: Path) -> None:
    subprocess.run(
        [browser, "--headless", "--disable-gpu", "--hide-scrollbars", f"--window-size={SIZE[0]},{SIZE[1]}",
         "--virtual-time-budget=12000", f"--user-data-dir={profile}", f"--screenshot={out}", f"{URL}?{query}"],
        check=True, capture_output=True, timeout=120)


def main() -> None:
    browser = next(b for b in BROWSERS if Path(b).exists())
    IMG.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="dash_"))
    try:
        frames = []
        for k, query in enumerate(FRAMES):
            png = tmp / f"f{k}.png"
            shot(browser, query, png, tmp / "profile")
            frames.append(Image.open(png).convert("RGB"))
        frames[1].save(IMG / "dashboard.png", optimize=True)
        small = [f.resize((1280, int(1280 * SIZE[1] / SIZE[0])), Image.LANCZOS) for f in frames]
        palette = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in small]
        palette[0].save(IMG / "dashboard.gif", save_all=True, append_images=palette[1:], duration=2200, loop=0,
                        optimize=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    for name in ("dashboard.png", "dashboard.gif"):
        print(name, round((IMG / name).stat().st_size / 1024), "КБ")


if __name__ == "__main__":
    main()

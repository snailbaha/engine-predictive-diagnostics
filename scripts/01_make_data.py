"""Шаг 1 конвейера: генерация наборов данных и статистик нормализации."""
from __future__ import annotations

import json

from engine_diag import config as C
from engine_diag.dataset import build_all


def main() -> None:
    info = build_all()
    C.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (C.REPORTS_DIR / "data.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False))


if __name__ == "__main__":
    main()

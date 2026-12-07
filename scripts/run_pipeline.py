"""Воспроизводимый конвейер проекта.

    python scripts/run_pipeline.py --stage all        # всё по порядку
    python scripts/run_pipeline.py --stage train      # данные + обучение + оптимизация
    python scripts/run_pipeline.py --stage analyze    # бенчмарки и анализ (модели уже есть)
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
TRAIN = ["01_make_data.py", "02_train.py", "03_optimize.py"]
ANALYZE = ["04_benchmark.py", "05_roofline.py", "06_adversarial.py", "07_explain.py",
           "08_fairness.py", "09_drift_demo.py", "10_loadtest.py", "11_figures.py"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["train", "analyze", "all"], default="all")
    args = parser.parse_args()
    steps = {"train": TRAIN, "analyze": ANALYZE, "all": TRAIN + ANALYZE}[args.stage]
    for step in steps:
        print(f"\n=== {step} ===", flush=True)
        t0 = time.time()
        subprocess.run([sys.executable, "-u", "-X", "utf8", "-W", "ignore", str(HERE / step)], check=True)
        print(f"--- {step}: {time.time() - t0:.0f} с", flush=True)


if __name__ == "__main__":
    main()

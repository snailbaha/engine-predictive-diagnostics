"""Проверка правдоподобия симулятора: статистики датчиков по классам и типам двигателей."""
from __future__ import annotations

import numpy as np

from engine_diag import config as C
from engine_diag.dataset import make_split


def main() -> None:
    rng = np.random.default_rng(0)
    s = make_split(6000, rng, engine_probs=[1 / 3] * 3)
    print(f"окон: {len(s)}, форма: {s.x.shape}, NaN: {int(np.isnan(s.x).sum())}")
    header = "группа".ljust(34) + "".join(n[:11].rjust(12) for n in C.SENSORS)
    print(header)
    for e, ename in enumerate(C.ENGINES):
        for c, cname in enumerate(C.CLASSES):
            m = (s.engine == e) & (s.y == c)
            mean = s.x[m].mean(axis=(0, 2))
            print(f"{ename}/{cname}".ljust(34) + "".join(f"{v:12.2f}" for v in mean))
    print("\nдиапазоны (мин / макс):")
    for i, n in enumerate(C.SENSORS):
        print(f"  {n:14s} {s.x[:, i].min():9.2f} {s.x[:, i].max():9.2f}")


if __name__ == "__main__":
    main()

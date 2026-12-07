"""Сводные рисунки: примеры сигналов, матрица ошибок, компромисс «размер — точность»."""
from __future__ import annotations

import json

import numpy as np

from engine_diag import config as C
from engine_diag.plotting import BLUE, GREEN, GREY, ORANGE, RED, plt, save, setup
from engine_diag.simulator import simulate_one


def signals() -> None:
    cases = [("normal", "coolant_temp"), ("overheating", "coolant_temp"),
             ("low_oil_pressure", "oil_pressure"), ("intake_leak", "fuel_trim"), ("misfire", "rpm")]
    t = np.arange(C.WINDOW) / C.SAMPLE_RATE_HZ
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 2.9))
    units = {"coolant_temp": "°C", "oil_pressure": "бар", "fuel_trim": "%", "rpm": "об/мин"}
    for ax, (fault, sensor) in zip(axes, cases[1:], strict=True):
        s = C.SENSORS.index(sensor)
        normal = simulate_one("petrol_na", "city", "normal", seed=4)
        faulty = simulate_one("petrol_na", "city", fault, severity=0.8, seed=4)
        ax.plot(t, normal[:, s], color=GREY, label="Исправен")
        ax.plot(t, faulty[:, s], color=RED, label=C.CLASS_LABELS_RU[C.CLASSES.index(fault)])
        ax.set_title(f"{C.SENSOR_LABELS_RU[s]}, {units[sensor]}", fontsize=10)
        ax.set_xlabel("Время, с")
        ax.legend(fontsize=7.5)
    save(fig, "signals")


def confusion() -> None:
    training = json.loads((C.REPORTS_DIR / "training.json").read_text(encoding="utf-8"))
    cm = np.array(training["student"]["confusion"], dtype=float)
    share = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    short = ["Норма", "Перегрев", "Масло", "Впуск", "Пропуски"]
    ax.set_xticks(range(5), short, fontsize=8)
    ax.set_yticks(range(5), short, fontsize=8)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{share[i, j]:.3f}", ha="center", va="center", fontsize=8,
                    color="white" if share[i, j] > 0.5 else "black")
    ax.set_xlabel("Предсказано")
    ax.set_ylabel("Истинный класс")
    ax.set_title("Матрица ошибок (доли по строкам), тест")
    ax.grid(False)
    save(fig, "confusion")


def severity() -> None:
    training = json.loads((C.REPORTS_DIR / "training.json").read_text(encoding="utf-8"))
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    for key, label, color, ls in (("baseline", "Исходная сеть (119 тыс. параметров)", BLUE, "-"),
                                  ("student", "Дистиллированная (8 тыс.)", RED, "--")):
        bins = training[key]["by_severity"]
        ax.plot(range(len(bins)), [b["detected"] for b in bins.values()], marker="o", color=color, ls=ls,
                label=label)
    labels = [k.replace("-", "–").replace(".", ",") for k in training["student"]["by_severity"]]
    ax.set_xticks(range(len(labels)), labels)
    ax.set_ylim(0.4, 1.02)
    ax.set_xlabel("Выраженность неисправности (0 — нет, 1 — полностью развита)")
    ax.set_ylabel("Доля обнаруженных неисправностей")
    ax.set_title("Раннее обнаружение: полнота в зависимости от выраженности")
    ax.legend(fontsize=8, loc="lower right")
    save(fig, "severity")


def tradeoff() -> None:
    opt = json.loads((C.REPORTS_DIR / "optimization.json").read_text(encoding="utf-8"))
    bench = json.loads((C.REPORTS_DIR / "benchmark.json").read_text(encoding="utf-8"))
    items = [("baseline_fp32", "ONNX FP32", BLUE, (12, 2)), ("baseline_int8", "ONNX INT8", GREEN, (-62, -22)),
             ("pruned_fp32", "Прунинг 60 %", GREY, (12, -4)), ("student_fp32", "Дистилл. FP32", ORANGE, (9, 6)),
             ("student_int8", "Дистилл. INT8", RED, (9, -22))]
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for key, label, color, offset in items:
        lat = bench["edge"][key]["1"]["p50_ms"]
        ax.scatter(lat, opt[key]["accuracy"] * 100, s=opt[key]["size_kb"] * 1.2 + 25, color=color,
                   alpha=0.85, edgecolor="black", lw=0.6, zorder=3)
        ax.annotate(f"{label}\n{opt[key]['size_kb']:.0f} КБ", (lat, opt[key]["accuracy"] * 100),
                    textcoords="offset points", xytext=offset, fontsize=8)
    ax.set_xlabel("Задержка p50 на окно, мс (профиль Edge, 1 ядро)")
    ax.set_ylabel("Точность на тесте, %")
    ax.set_title("Компромисс «задержка — точность — размер»\n(площадь круга — размер файла)")
    ax.margins(x=0.25, y=0.3)
    save(fig, "tradeoff")


def main() -> None:
    setup()
    signals()
    confusion()
    severity()
    tradeoff()
    print("рисунки сохранены в", C.FIGURES_DIR)


if __name__ == "__main__":
    main()

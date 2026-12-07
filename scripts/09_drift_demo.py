"""Проверка мониторинга дрейфа: реагирует ли PSI на сдвиг данных и что при этом с точностью.

Поток из трёх фаз по 600 окон:
  1) данные как в обучении;
  2) калибровка датчика «уплыла»: температура ОЖ +6 °C, MAF −10 %;
  3) смена парка: только дизели на трассе.
"""
from __future__ import annotations

import json

import numpy as np

from engine_diag import config as C
from engine_diag.dataset import make_split
from engine_diag.drift import PSI_ALERT, PSI_WARN, DriftMonitor
from engine_diag.inference import DiagnosticEngine
from engine_diag.plotting import BLUE, GREEN, GREY, ORANGE, RED, plt, save, setup
from engine_diag.simulator import simulate

PHASE = 600
STEP = 50


def main() -> None:
    setup()
    rng = np.random.default_rng(7)
    engine = DiagnosticEngine(C.MODELS_DIR, "student_int8.onnx")
    monitor = DriftMonitor(C.MODELS_DIR / "drift_reference.json", size=300, min_samples=100)

    p1 = make_split(PHASE, rng)
    p2 = make_split(PHASE, rng)
    p2.x[:, C.SENSORS.index("coolant_temp")] += 6.0
    p2.x[:, C.SENSORS.index("maf")] *= 0.90
    y3 = rng.choice(C.N_CLASSES, PHASE, p=C.CLASS_PROBS)
    sev3 = np.where(y3 == 0, 0.0, rng.uniform(0.05, 1.0, PHASE))
    x3 = simulate(np.full(PHASE, 2), np.full(PHASE, 1), y3, sev3, rng)

    xs = np.concatenate([p1.x, p2.x, x3])
    ys = np.concatenate([p1.y, p2.y, y3])
    timeline = []
    correct_buf = []
    for i in range(len(xs)):
        window = xs[i].T
        r = engine.predict(window[None])[0]
        monitor.update(window)
        correct_buf.append(C.CLASSES.index(r["fault"]) == ys[i])
        if (i + 1) % STEP == 0:
            rep = monitor.report()
            timeline.append({
                "window": i + 1,
                "psi": rep["psi"],
                "psi_max": max(rep["psi"].values()) if rep["ready"] else None,
                "status": rep["status"],
                "accuracy_last_300": float(np.mean(correct_buf[-300:])),
            })
    phases = {}
    for k, name in enumerate(("reference", "sensor_miscalibration", "fleet_shift")):
        seg = slice(k * PHASE, (k + 1) * PHASE)
        phases[name] = {"accuracy": float(np.mean(correct_buf[seg])),
                        "psi_max_at_end": timeline[(k + 1) * PHASE // STEP - 1]["psi_max"],
                        "status_at_end": timeline[(k + 1) * PHASE // STEP - 1]["status"]}
    report = {"phase_windows": PHASE, "thresholds": {"warning": PSI_WARN, "alert": PSI_ALERT},
              "phases": phases, "timeline": timeline}
    (C.REPORTS_DIR / "drift.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for name, p in phases.items():
        print(f"{name:24s} точность={p['accuracy']:.4f}  max PSI={p['psi_max_at_end']:.3f}  {p['status_at_end']}")

    ready = [t for t in timeline if t["psi_max"] is not None]
    w = [t["window"] for t in ready]
    fig, ax = plt.subplots(figsize=(8.6, 3.8))
    for sensor, color in (("coolant_temp", RED), ("maf", ORANGE), ("map", BLUE), ("rpm", GREEN)):
        ax.plot(w, [t["psi"][sensor] for t in ready], color=color, marker="o", ms=3,
                label=C.SENSOR_LABELS_RU[C.SENSORS.index(sensor)])
    ax.axhline(PSI_ALERT, color="black", ls="--", lw=1)
    ax.text(w[0], PSI_ALERT * 1.15, "порог тревоги 0,25", fontsize=8)
    for k, label in enumerate(("как в обучении", "датчики «уплыли»", "только дизель, трасса")):
        ax.axvspan(k * PHASE, (k + 1) * PHASE, color=GREY, alpha=0.06 + 0.06 * k, lw=0)
        ax.text(k * PHASE + PHASE / 2, 0.012, label, ha="center", fontsize=8)
    ax.set_yscale("log")
    ax.set_ylim(0.008, None)
    ax.set_xlabel("Номер окна в потоке")
    ax.set_ylabel("PSI (скользящие 300 окон)")
    ax.set_title("Мониторинг дрейфа входных данных")
    ax2 = ax.twinx()
    ax2.plot([t["window"] for t in timeline], [t["accuracy_last_300"] for t in timeline], color="black", lw=1.5,
             ls=":", label="Точность (300 окон)")
    ax2.set_ylim(0.5, 1.0)
    ax2.set_ylabel("Точность")
    ax2.grid(False)
    ax2.spines["right"].set_visible(True)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=5)
    save(fig, "drift")


if __name__ == "__main__":
    main()

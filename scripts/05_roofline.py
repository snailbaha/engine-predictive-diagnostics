"""Анализ по модели Roofline.

Модель Roofline ограничивает достижимую производительность P (операций/с):
    P <= min(P_peak, AI * B),
где P_peak — пиковая вычислительная производительность, B — пропускная
способность памяти, AI — арифметическая интенсивность (операций на байт).

Здесь:
  P_peak измеряется умножением матриц FP32 (BLAS, AVX2/FMA),
  B      измеряется копированием массива, не помещающегося в кэш,
  AI     считается по слоям сети: операции / (вход + веса + выход в байтах),
  достигнутая P = операции модели / измеренное время вывода.

Для INT8-моделей «операции» целочисленные, а потолок измерен для FP32,
поэтому их положение относительно потолка — ориентир, а не точная оценка.
"""
from __future__ import annotations

import json
import time

import numpy as np
import psutil
from threadpoolctl import threadpool_limits

from engine_diag import config as C
from engine_diag.dataset import load_norm, load_split, normalize
from engine_diag.models import BASELINE_CHANNELS, STUDENT_CHANNELS
from engine_diag.optimize import INPUT_NAME, make_session
from engine_diag.plotting import BLUE, GREEN, GREY, ORANGE, RED, plt, save, setup

VARIANTS = [
    ("baseline_fp32", BASELINE_CHANNELS, 4, "ONNX FP32", BLUE),
    ("baseline_int8", BASELINE_CHANNELS, 1, "ONNX INT8", ORANGE),
    ("student_fp32", STUDENT_CHANNELS, 4, "Дистилл. FP32", GREEN),
    ("student_int8", STUDENT_CHANNELS, 1, "Дистилл. INT8", RED),
]


def layer_table(channels: tuple[int, int, int], bytes_per_value: int) -> list[dict]:
    """Операции и трафик памяти по слоям FaultCNN для одного окна."""
    c1, c2, c3 = channels
    specs = [  # имя, C_in, C_out, k, длина на входе, длина на выходе свёртки
        ("conv1", C.N_SENSORS, c1, 5, C.WINDOW, C.WINDOW),
        ("conv2", c1, c2, 5, C.WINDOW // 2, C.WINDOW // 2),
        ("conv3", c2, c3, 3, C.WINDOW // 4, C.WINDOW // 4),
    ]
    rows = []
    for name, cin, cout, k, lin, lout in specs:
        macs = cin * cout * k * lout
        values = cin * lin + cin * cout * k + cout * lout
        rows.append({"layer": name, "flops": 2 * macs, "bytes": values * bytes_per_value})
    rows.append({"layer": "linear", "flops": 2 * c3 * C.N_CLASSES,
                 "bytes": (c3 + c3 * C.N_CLASSES + C.N_CLASSES) * bytes_per_value})
    for r in rows:
        r["ai"] = r["flops"] / r["bytes"]
    return rows


def peak_gflops(threads: int, n: int = 1024, repeats: int = 8) -> float:
    rng = np.random.default_rng(0)
    a = rng.standard_normal((n, n), dtype=np.float32)
    b = rng.standard_normal((n, n), dtype=np.float32)
    best = float("inf")
    with threadpool_limits(limits=threads):
        a @ b
        for _ in range(repeats):
            t = time.perf_counter()
            a @ b
            best = min(best, time.perf_counter() - t)
    return 2 * n**3 / best / 1e9


def memory_bandwidth_gbs(size_mb: int = 512, repeats: int = 6) -> float:
    """Копирование большого массива: читается и записывается по size байт."""
    src = np.ones(size_mb * 1024 * 1024 // 8, dtype=np.float64)
    dst = np.empty_like(src)
    best = float("inf")
    for _ in range(repeats):
        t = time.perf_counter()
        np.copyto(dst, src)
        best = min(best, time.perf_counter() - t)
    return 2 * src.nbytes / best / 1e9


def latency_s(path, x: np.ndarray, n: int) -> float:
    sess = make_session(path, threads=1)
    for _ in range(max(n // 10, 5)):
        sess.run(None, {INPUT_NAME: x})
    t = time.perf_counter()
    for _ in range(n):
        sess.run(None, {INPUT_NAME: x})
    return (time.perf_counter() - t) / n


def measure() -> dict:
    proc = psutil.Process()
    cpus = proc.cpu_affinity()
    proc.cpu_affinity([cpus[0]])
    peak1 = peak_gflops(1)
    bw1 = memory_bandwidth_gbs()
    proc.cpu_affinity(cpus)
    peak6 = peak_gflops(6)

    mean, std = load_norm()
    x = normalize(load_split("test").x[:128], mean, std)
    proc.cpu_affinity([cpus[0]])
    points = {}
    for name, channels, bpv, label, _ in VARIANTS:
        layers = layer_table(channels, bpv)
        flops = sum(r["flops"] for r in layers)
        nbytes = sum(r["bytes"] for r in layers)
        entry = {"label": label, "layers": layers, "flops_per_window": flops,
                 "bytes_per_window": nbytes, "ai": flops / nbytes, "runs": {}}
        for batch, n in ((1, 3000), (128, 150)):
            t = latency_s(C.MODELS_DIR / f"{name}.onnx", x[:batch], n)
            gops = flops * batch / t / 1e9
            entry["runs"][str(batch)] = {
                "latency_ms": t * 1000, "achieved_gops": gops, "share_of_peak": gops / peak1,
            }
        points[name] = entry
        print(f"{name:14s} операций/окно={flops / 1e6:.2f} млн  AI={entry['ai']:.1f} оп/байт  "
              f"достигнуто: {entry['runs']['1']['achieved_gops']:.1f} (пакет 1) / "
              f"{entry['runs']['128']['achieved_gops']:.1f} (пакет 128) Гоп/с")
    proc.cpu_affinity(cpus)
    print(f"пик 1 ядро: {peak1:.1f} GFLOP/s, 6 ядер: {peak6:.1f} GFLOP/s, память: {bw1:.1f} ГБ/с, "
          f"точка перегиба AI={peak1 / bw1:.1f}")
    return {"peak_gflops_1_core": peak1, "peak_gflops_6_cores": peak6,
            "memory_bandwidth_gb_s": bw1, "ridge_point_ai": peak1 / bw1, "models": points}


def plot(report: dict) -> None:
    peak1, bw1, points = report["peak_gflops_1_core"], report["memory_bandwidth_gb_s"], report["models"]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ai = np.logspace(-1, 3, 200)
    ax.plot(ai, np.minimum(peak1, ai * bw1), color="black", lw=2, label="Roofline, 1 ядро")
    ax.axvline(peak1 / bw1, color=GREY, ls=":", lw=1)
    ax.text(peak1 / bw1 * 0.88, 130, f"точка перегиба\nAI = {peak1 / bw1:.1f}", fontsize=8, color=GREY,
            ha="right")
    for name, _, _, label, color in VARIANTS:
        p = points[name]
        ax.scatter(p["ai"], p["runs"]["1"]["achieved_gops"], color=color, marker="o", s=45, zorder=3,
                   label=f"{label}, пакет 1")
        ax.scatter(p["ai"], p["runs"]["128"]["achieved_gops"], color=color, marker="^", s=55, zorder=3,
                   label=f"{label}, пакет 128")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(2, 200)
    ax.set_xlabel("Арифметическая интенсивность, операций на байт")
    ax.set_ylabel("Производительность, Гоп/с")
    ax.set_title(f"Модель Roofline: пик {peak1:.0f} GFLOP/s, память {bw1:.0f} ГБ/с (1 ядро Ryzen 5 5500U)")
    ax.legend(fontsize=7.5, ncol=2, loc="lower right")
    save(fig, "roofline")


def main() -> None:
    import sys

    setup()
    path = C.REPORTS_DIR / "roofline.json"
    if "--plot-only" in sys.argv and path.exists():
        report = json.loads(path.read_text(encoding="utf-8"))
    else:
        report = measure()
        path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    plot(report)


if __name__ == "__main__":
    main()

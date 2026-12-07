"""Бенчмарк вариантов модели: задержка, пропускная способность, масштабирование, энергия.

Платформы:
  edge    — эмуляция бортового устройства: процесс привязан к одному ядру, 1 поток;
  cpu     — все 6 ядер / 12 потоков ноутбука;
  igpu    — встроенный GPU AMD Radeon через DirectML (только FP32-модели).

Энергия оценивается по процессорному времени: E = t_cpu * P_ядра, где
P_ядра = TDP / число ядер. Это оценка, а не измерение ваттметром.
"""
from __future__ import annotations

import json
import platform
import sys
import time

import numpy as np
import onnxruntime as ort
import psutil
import torch

from engine_diag import config as C
from engine_diag.dataset import load_norm, load_split, normalize
from engine_diag.models import BASELINE_CHANNELS, FaultCNN
from engine_diag.optimize import INPUT_NAME, make_session
from engine_diag.plotting import BLUE, GREEN, GREY, ORANGE, RED, plt, save, setup

TDP_W = 15.0          # AMD Ryzen 5 5500U
N_CORES = 6
P_CORE_W = TDP_W / N_CORES
BATCHES = [1, 8, 32, 128]
VARIANTS = ["baseline_fp32", "baseline_int8", "pruned_fp32", "student_fp32", "student_int8"]
LABELS = {
    "pytorch_fp32": "PyTorch\nFP32",
    "baseline_fp32": "ONNX\nFP32",
    "baseline_int8": "ONNX\nINT8",
    "pruned_fp32": "Прунинг\n60 %",
    "student_fp32": "Дистилл.\nFP32",
    "student_int8": "Дистилл.\nINT8",
}


def measure(fn, x: np.ndarray, n: int, warmup: int) -> dict:
    for _ in range(warmup):
        fn(x)
    lat = np.empty(n)
    cpu0 = time.process_time()
    wall0 = time.perf_counter()
    for i in range(n):
        t = time.perf_counter_ns()
        fn(x)
        lat[i] = (time.perf_counter_ns() - t) / 1e6
    wall = time.perf_counter() - wall0
    cpu = time.process_time() - cpu0
    batch = x.shape[0]
    return {
        "p50_ms": float(np.percentile(lat, 50)),
        "p95_ms": float(np.percentile(lat, 95)),
        "p99_ms": float(np.percentile(lat, 99)),
        "mean_ms": float(lat.mean()),
        "throughput_per_s": float(n * batch / wall),
        "cpu_ms_per_window": float(cpu / (n * batch) * 1000),
        "energy_mj_per_window": float(cpu / (n * batch) * P_CORE_W * 1000),
    }


def runs_for(batch: int) -> tuple[int, int]:
    return {1: (3000, 300), 8: (1000, 100), 32: (400, 40), 128: (150, 15)}[batch]


def main() -> None:
    setup()
    saved = C.REPORTS_DIR / "benchmark.json"
    if "--plot-only" in sys.argv and saved.exists():
        plot(json.loads(saved.read_text(encoding="utf-8")))
        return
    proc = psutil.Process()
    all_cpus = proc.cpu_affinity()
    mean, std = load_norm()
    test = load_split("test")
    x_all = normalize(test.x[:512], mean, std)
    report: dict = {
        "machine": {
            "cpu": "AMD Ryzen 5 5500U (6 ядер / 12 потоков, AVX2)",
            "platform": platform.platform(),
            "onnxruntime": ort.__version__,
            "torch": torch.__version__,
            "tdp_w": TDP_W,
        },
        "edge": {}, "cpu": {}, "igpu": {}, "thread_scaling": {},
    }

    torch_model = FaultCNN(BASELINE_CHANNELS)
    torch_model.load_state_dict(torch.load(C.MODELS_DIR / "baseline.pt"))
    torch_model.eval()

    def torch_fn(x):
        with torch.inference_mode():
            return torch_model(torch.from_numpy(x))

    # ---------------- edge: одно ядро ----------------------------------------
    proc.cpu_affinity([all_cpus[0]])
    torch.set_num_threads(1)
    print("edge (1 ядро):")
    report["edge"]["pytorch_fp32"] = {
        str(b): measure(torch_fn, x_all[:b], *runs_for(b)) for b in BATCHES}
    for name in VARIANTS:
        sess = make_session(C.MODELS_DIR / f"{name}.onnx", threads=1)
        fn = lambda x, s=sess: s.run(None, {INPUT_NAME: x})  # noqa: E731
        report["edge"][name] = {str(b): measure(fn, x_all[:b], *runs_for(b)) for b in BATCHES}
    for name, r in report["edge"].items():
        print(f"  {name:14s} p50={r['1']['p50_ms']:.3f} мс  p99={r['1']['p99_ms']:.3f} мс  "
              f"{r['128']['throughput_per_s']:.0f} окон/с (пакет 128)")

    # ---------------- cpu: все ядра ------------------------------------------
    proc.cpu_affinity(all_cpus)
    torch.set_num_threads(N_CORES)
    print("cpu (6 ядер):")
    report["cpu"]["pytorch_fp32"] = {
        str(b): measure(torch_fn, x_all[:b], *runs_for(b)) for b in BATCHES}
    for name in VARIANTS:
        sess = make_session(C.MODELS_DIR / f"{name}.onnx", threads=N_CORES)
        fn = lambda x, s=sess: s.run(None, {INPUT_NAME: x})  # noqa: E731
        report["cpu"][name] = {str(b): measure(fn, x_all[:b], *runs_for(b)) for b in BATCHES}
    for name, r in report["cpu"].items():
        print(f"  {name:14s} p50={r['1']['p50_ms']:.3f} мс  {r['128']['throughput_per_s']:.0f} окон/с (пакет 128)")

    # ---------------- масштабирование по потокам -----------------------------
    for name in ("baseline_fp32", "student_int8"):
        report["thread_scaling"][name] = {}
        for threads in (1, 2, 4, 6):
            sess = make_session(C.MODELS_DIR / f"{name}.onnx", threads=threads)
            fn = lambda x, s=sess: s.run(None, {INPUT_NAME: x})  # noqa: E731
            report["thread_scaling"][name][str(threads)] = measure(fn, x_all[:128], 150, 15)["throughput_per_s"]

    # ---------------- встроенный GPU -----------------------------------------
    if "DmlExecutionProvider" in ort.get_available_providers():
        print("igpu (DirectML):")
        for name in ("baseline_fp32", "student_fp32"):
            try:
                sess = make_session(C.MODELS_DIR / f"{name}.onnx", provider="DmlExecutionProvider")
                assert sess.get_providers()[0] == "DmlExecutionProvider"
                fn = lambda x, s=sess: s.run(None, {INPUT_NAME: x})  # noqa: E731
                res = {}
                for b in BATCHES:
                    n, w = runs_for(b)
                    r = measure(fn, x_all[:b], max(n // 5, 60), max(w // 5, 10))
                    # для GPU процессорное время не отражает энергию: верхняя оценка — весь TDP
                    r["energy_mj_per_window"] = float(TDP_W * 1000 / r["throughput_per_s"])
                    r["energy_note"] = "верхняя оценка: TDP * время"
                    res[str(b)] = r
                report["igpu"][name] = res
                print(f"  {name:14s} p50={res['1']['p50_ms']:.3f} мс  "
                      f"{res['128']['throughput_per_s']:.0f} окон/с (пакет 128)")
            except Exception as exc:  # noqa: BLE001
                report["igpu"][name] = {"error": str(exc)[:300]}
                print(f"  {name}: ошибка DirectML: {str(exc)[:200]}")
    else:
        report["igpu"] = {"error": "DmlExecutionProvider недоступен"}

    (C.REPORTS_DIR / "benchmark.json").write_text(json.dumps(report, indent=2, ensure_ascii=False),
                                                 encoding="utf-8")

    plot(report)


def plot(report: dict) -> None:
    order = ["pytorch_fp32", *VARIANTS]
    colors = [GREY, BLUE, GREEN, BLUE, ORANGE, RED]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    p50 = [report["edge"][k]["1"]["p50_ms"] for k in order]
    p99 = [report["edge"][k]["1"]["p99_ms"] for k in order]
    ax = axes[0]
    bars = ax.bar(range(len(order)), p50, color=colors)
    ax.errorbar(range(len(order)), p50, yerr=[np.zeros(len(order)), np.array(p99) - np.array(p50)],
                fmt="none", ecolor="black", capsize=3, lw=1)
    for rect, v, top in zip(bars, p50, p99, strict=True):
        ax.text(rect.get_x() + rect.get_width() / 2, top + 0.02, f"{v:.3f}", ha="center", va="bottom",
                fontsize=8)
    ax.set_xticks(range(len(order)), [LABELS[k] for k in order], fontsize=8)
    ax.set_ylabel("Задержка, мс")
    ax.set_title("Задержка на одно окно, профиль Edge (1 ядро)\nстолбец — p50, «ус» — p99")
    ax.grid(axis="x", visible=False)

    ax = axes[1]
    thr = [report["edge"][k]["128"]["throughput_per_s"] for k in order]
    bars = ax.bar(range(len(order)), thr, color=colors)
    for rect, v in zip(bars, thr, strict=True):
        ax.text(rect.get_x() + rect.get_width() / 2, v, f"{v:,.0f}".replace(",", " "), ha="center",
                va="bottom", fontsize=8)
    ax.set_xticks(range(len(order)), [LABELS[k] for k in order], fontsize=8)
    ax.set_ylabel("Окон в секунду")
    ax.set_title("Пропускная способность, профиль Edge\n(пакет 128)")
    ax.grid(axis="x", visible=False)
    save(fig, "bench_edge")

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    ax = axes[0]
    series = [("Edge: 1 ядро, дистилл. INT8", report["edge"]["student_int8"], RED, "-"),
              ("CPU: 6 ядер, дистилл. INT8", report["cpu"]["student_int8"], ORANGE, "-"),
              ("Edge: 1 ядро, ONNX FP32", report["edge"]["baseline_fp32"], BLUE, "--"),
              ("CPU: 6 ядер, ONNX FP32", report["cpu"]["baseline_fp32"], GREEN, "--")]
    if "1" in report["igpu"].get("baseline_fp32", {}):
        series.append(("iGPU DirectML, ONNX FP32", report["igpu"]["baseline_fp32"], "black", ":"))
    for label, r, color, ls in series:
        ax.plot(BATCHES, [r[str(b)]["throughput_per_s"] for b in BATCHES], marker="o", ms=4,
                color=color, ls=ls, label=label)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(BATCHES, [str(b) for b in BATCHES])
    ax.set_xlabel("Размер пакета")
    ax.set_ylabel("Окон в секунду")
    ax.set_title("Пропускная способность по платформам")
    ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)

    ax = axes[1]
    for name, color, label in (("baseline_fp32", BLUE, "ONNX FP32"), ("student_int8", RED, "Дистилл. INT8")):
        s = report["thread_scaling"][name]
        base = s["1"]
        ax.plot([1, 2, 4, 6], [s[str(t)] / base for t in (1, 2, 4, 6)], marker="o", color=color, label=label)
    ax.plot([1, 6], [1, 6], color=GREY, ls=":", label="Идеальное ускорение")
    ax.set_xticks([1, 2, 4, 6])
    ax.set_xlabel("Число потоков")
    ax.set_ylabel("Ускорение относительно 1 потока")
    ax.set_title("Масштабирование по ядрам (пакет 128)")
    ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    save(fig, "bench_platforms")


if __name__ == "__main__":
    main()

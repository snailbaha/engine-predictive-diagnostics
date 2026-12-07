"""Объяснимость (XAI): интегрированные градиенты (Captum) и проверка окклюзией.

Для каждого класса неисправности считается средний модуль атрибуции по датчикам.
Независимая проверка: датчик заменяется средним значением (окклюзия) и измеряется
падение полноты по классу. Если методы согласованы, объяснениям можно доверять.
"""
from __future__ import annotations

import json

import numpy as np
import torch
from captum.attr import IntegratedGradients
from scipy.stats import spearmanr

from engine_diag import config as C
from engine_diag.dataset import load_split
from engine_diag.models import STUDENT_CHANNELS, FaultCNN
from engine_diag.plotting import BLUE, RED, plt, save, setup
from engine_diag.train import predict_logits, to_tensor

N_PER_CLASS = 200

# датчики, которые симулятор действительно меняет при каждой неисправности
EXPECTED = {
    "overheating": {"coolant_temp"},
    "low_oil_pressure": {"oil_pressure"},
    "intake_leak": {"fuel_trim", "map"},
    "misfire": {"rpm", "fuel_trim", "map"},
}


def main() -> None:
    setup()
    torch.manual_seed(C.SEED)
    test = load_split("test")
    x, y = to_tensor(test)
    model = FaultCNN(STUDENT_CHANNELS)
    model.load_state_dict(torch.load(C.MODELS_DIR / "student.pt"))
    model.eval()
    pred = predict_logits(model, x).argmax(1)
    ig = IntegratedGradients(model)

    attribution = np.zeros((C.N_CLASSES, C.N_SENSORS))
    occlusion = np.zeros((C.N_CLASSES, C.N_SENSORS))
    deltas = []
    example = None
    for c in range(C.N_CLASSES):
        idx = torch.nonzero((y == c) & (pred == c)).flatten()[:N_PER_CLASS]
        xc = x[idx]
        attr, delta = ig.attribute(xc, baselines=torch.zeros_like(xc), target=c, n_steps=64,
                                   return_convergence_delta=True, internal_batch_size=512)
        deltas.append(delta.abs().numpy())
        share = attr.abs().sum(dim=2)
        share = share / share.sum(dim=1, keepdim=True)
        attribution[c] = share.mean(dim=0).numpy()
        # окклюзия на всех окнах класса
        all_idx = torch.nonzero(y == c).flatten()
        base_recall = float((pred[all_idx] == c).float().mean())
        for s in range(C.N_SENSORS):
            xo = x[all_idx].clone()
            xo[:, s, :] = 0.0   # 0 в нормализованном пространстве = среднее значение датчика
            recall = float((predict_logits(model, xo).argmax(1) == c).float().mean())
            occlusion[c, s] = base_recall - recall
        if c == C.CLASSES.index("overheating"):
            example = {"x": test.x[idx[0]].tolist(), "attr": attr[0].numpy().tolist()}

    deltas = np.concatenate(deltas)
    agreement = {}
    top_match = {}
    for c in range(1, C.N_CLASSES):
        name = C.CLASSES[c]
        rho = spearmanr(attribution[c], occlusion[c]).statistic
        agreement[name] = float(rho)
        top = C.SENSORS[int(attribution[c].argmax())]
        top_match[name] = {"top_sensor": top, "expected": sorted(EXPECTED[name]),
                           "match": top in EXPECTED[name]}
    report = {
        "method": "Integrated Gradients (Captum), 64 шага, базовая точка — средние значения датчиков",
        "n_per_class": N_PER_CLASS,
        "attribution_share": {C.CLASSES[c]: dict(zip(C.SENSORS, attribution[c].round(4).tolist(), strict=True))
                              for c in range(C.N_CLASSES)},
        "occlusion_recall_drop": {C.CLASSES[c]: dict(zip(C.SENSORS, occlusion[c].round(4).tolist(), strict=True))
                                  for c in range(C.N_CLASSES)},
        "completeness_delta_mean": float(deltas.mean()),
        "completeness_delta_max": float(deltas.max()),
        "spearman_ig_vs_occlusion": agreement,
        "top_sensor": top_match,
    }
    (C.REPORTS_DIR / "explain.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("главный датчик по классам:", {k: (v["top_sensor"], v["match"]) for k, v in top_match.items()})
    print("согласие IG и окклюзии (Спирмен):", {k: round(v, 2) for k, v in agreement.items()})
    print(f"погрешность полноты IG: средняя {deltas.mean():.4f}, макс. {deltas.max():.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 3.8), constrained_layout=True)
    for ax, data, title, cmap in (
        (axes[0], attribution, "Интегрированные градиенты:\nдоля атрибуции датчика", "Blues"),
        (axes[1], occlusion, "Окклюзия: падение полноты\nпри скрытии датчика", "Oranges"),
    ):
        im = ax.imshow(data, cmap=cmap, aspect="auto", vmin=0)
        ax.set_xticks(range(C.N_SENSORS), C.SENSOR_LABELS_RU, rotation=35, ha="right", fontsize=8)
        ax.set_yticks(range(C.N_CLASSES), C.CLASS_LABELS_RU, fontsize=8)
        for i in range(C.N_CLASSES):
            for j in range(C.N_SENSORS):
                v = data[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if v > data.max() * 0.55 else "black")
        ax.set_title(title)
        ax.grid(False)
        fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    save(fig, "xai_heatmap")

    # пример: окно с перегревом и атрибуция по времени для температуры ОЖ
    xw, aw = np.array(example["x"]), np.array(example["attr"])
    s = C.SENSORS.index("coolant_temp")
    t = np.arange(C.WINDOW) / C.SAMPLE_RATE_HZ
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.2))
    axes[0].plot(t, xw[s], color=RED)
    axes[0].set_xlabel("Время, с")
    axes[0].set_ylabel("Температура ОЖ, °C")
    axes[0].set_title("Окно с перегревом: сигнал датчика")
    total = np.abs(aw).sum(axis=1)
    axes[1].bar(C.SENSOR_LABELS_RU, total / total.sum(), color=BLUE)
    axes[1].set_ylabel("Доля атрибуции")
    axes[1].set_title("Вклад датчиков в решение «Перегрев» для этого окна")
    axes[1].tick_params(axis="x", rotation=35, labelsize=8)
    axes[1].grid(axis="x", visible=False)
    save(fig, "xai_example")


if __name__ == "__main__":
    main()

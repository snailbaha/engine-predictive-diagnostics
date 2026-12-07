"""Справедливость: одинаково ли хорошо модель работает для разных автомобилей.

Защищаемых признаков людей в данных нет, поэтому группами служат тип двигателя
и режим езды: владелец дизеля не должен получать диагностику хуже, чем владелец
бензинового автомобиля. Дизель намеренно недопредставлен в обучении (15 %).

Метрики (бинарная постановка «есть неисправность / нет»):
  TPR — доля обнаруженных неисправностей (равенство возможностей, Hardt et al.);
  FPR — доля ложных тревог на исправных окнах;
  разность TPR и FPR между лучшей и худшей группой (equalized odds).
Смягчение: перевзвешивание обучающих примеров обратно частоте группы.
"""
from __future__ import annotations

import json

import numpy as np
import torch

from engine_diag import config as C
from engine_diag.dataset import load_split
from engine_diag.models import STUDENT_CHANNELS, FaultCNN
from engine_diag.plotting import BLUE, ORANGE, plt, save, setup
from engine_diag.train import predict_logits, to_tensor, train_classifier


def group_metrics(pred: np.ndarray, y: np.ndarray, group: np.ndarray, names: list[str]) -> dict:
    out = {}
    for g, name in enumerate(names):
        m = group == g
        p, t = pred[m], y[m]
        faulty, normal = t != 0, t == 0
        acc = float((p == t).mean())
        n = int(m.sum())
        out[name] = {
            "n": n,
            "accuracy": acc,
            "accuracy_ci95": float(1.96 * np.sqrt(acc * (1 - acc) / n)),
            "tpr": float((p[faulty] != 0).mean()),
            "fpr": float((p[normal] != 0).mean()),
            "fault_type_recall": float((p[faulty] == t[faulty]).mean()),
        }
    return out


def gaps(metrics: dict) -> dict:
    def spread(key: str) -> float:
        vals = [m[key] for m in metrics.values()]
        return float(max(vals) - min(vals))
    return {"accuracy_gap": spread("accuracy"), "tpr_gap": spread("tpr"), "fpr_gap": spread("fpr"),
            "fault_type_recall_gap": spread("fault_type_recall")}


def analyse(model, test) -> dict:
    x, _ = to_tensor(test)
    pred = predict_logits(model, x).argmax(1).numpy()
    by_engine = group_metrics(pred, test.y, test.engine, C.ENGINES)
    by_regime = group_metrics(pred, test.y, test.regime, C.REGIMES)
    return {"overall_accuracy": float((pred == test.y).mean()),
            "by_engine": by_engine, "engine_gaps": gaps(by_engine),
            "by_regime": by_regime, "regime_gaps": gaps(by_regime)}


def main() -> None:
    setup()
    train, val, test = load_split("train"), load_split("val"), load_split("test")
    model = FaultCNN(STUDENT_CHANNELS)
    model.load_state_dict(torch.load(C.MODELS_DIR / "student.pt"))
    model.eval()
    report = {"train_engine_share": dict(zip(
        C.ENGINES, (np.bincount(train.engine, minlength=3) / len(train)).round(4).tolist(), strict=True))}
    report["deployed"] = analyse(model, test)

    # смягчение: веса обратно пропорциональны доле группы «двигатель»
    freq = np.bincount(train.engine, minlength=3) / len(train)
    weight = (1.0 / (len(C.ENGINES) * freq))[train.engine]
    print("перевзвешенная модель:")
    fair, _ = train_classifier(train, val, STUDENT_CHANNELS, epochs=18, sample_weight=weight, verbose=False)
    torch.save(fair.state_dict(), C.MODELS_DIR / "student_reweighted.pt")
    report["reweighted"] = analyse(fair, test)

    (C.REPORTS_DIR / "fairness.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for key in ("deployed", "reweighted"):
        r = report[key]
        print(f"{key}: общая точность {r['overall_accuracy']:.4f}")
        for name, m in r["by_engine"].items():
            print(f"   {name:13s} acc={m['accuracy']:.4f}±{m['accuracy_ci95']:.4f} "
                  f"TPR={m['tpr']:.4f} FPR={m['fpr']:.4f}")
        print("   разрывы:", {k: round(v, 4) for k, v in r["engine_gaps"].items()})
    print("по режимам:", {k: round(v["accuracy"], 4) for k, v in report["deployed"]["by_regime"].items()})

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.9), constrained_layout=True)
    w = 0.38
    short = ["Бензин\nатмосферный", "Бензин\nтурбо", "Дизель"]
    for ax, key, title, lim in (
        (axes[0], "accuracy", "Точность по типам двигателя", (0.85, 1.0)),
        (axes[1], "tpr", "TPR: доля найденных неисправностей", (0.85, 1.0)),
        (axes[2], "fpr", "FPR: доля ложных тревог", None),
    ):
        pos = np.arange(len(C.ENGINES))
        for off, variant, color, label in ((-w / 2, "deployed", BLUE, "Исходная"),
                                           (w / 2, "reweighted", ORANGE, "С перевзвешиванием")):
            vals = [report[variant]["by_engine"][e][key] for e in C.ENGINES]
            bars = ax.bar(pos + off, vals, w, color=color, label=label)
            for rect, v in zip(bars, vals, strict=True):
                ax.text(rect.get_x() + rect.get_width() / 2, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(pos, short, fontsize=9)
        if lim:
            ax.set_ylim(*lim)
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, fontsize=9)
    save(fig, "fairness")


if __name__ == "__main__":
    main()

"""Шаг 2 конвейера: обучение моделей.

- baseline : FaultCNN (64-128-192)
- student  : FaultCNN (16-32-48), дистилляция знаний от baseline
- pruned   : baseline после прунинга 60 % весов и дообучения
- autoenc  : свёрточный автоэнкодер на исправных окнах
"""
from __future__ import annotations

import json

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from torch.nn.utils import prune

from engine_diag import config as C
from engine_diag.dataset import load_norm, load_split, normalize
from engine_diag.models import BASELINE_CHANNELS, STUDENT_CHANNELS, count_params
from engine_diag.train import (
    predict_logits,
    reconstruction_error,
    to_tensor,
    train_autoencoder,
    train_classifier,
)

PRUNE_AMOUNT = 0.6
SEVERITY_BINS = [(0.05, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0)]


def evaluate(model, split) -> dict:
    x, y = to_tensor(split)
    pred = predict_logits(model, x).argmax(1).numpy()
    faulty = split.y != 0
    by_severity = {}
    for lo, hi in SEVERITY_BINS:
        m = faulty & (split.severity >= lo) & (split.severity < hi + 1e-6)
        by_severity[f"{lo:.2f}-{hi:.2f}"] = {
            "n": int(m.sum()),
            "detected": float((pred[m] != 0).mean()),        # неисправность замечена
            "correct_type": float((pred[m] == split.y[m]).mean()),
        }
    return {
        "accuracy": float((pred == split.y).mean()),
        "macro_f1": float(f1_score(split.y, pred, average="macro")),
        "false_alarm_rate": float((pred[~faulty] != 0).mean()),
        "confusion": confusion_matrix(split.y, pred, labels=list(range(C.N_CLASSES))).tolist(),
        "by_severity": by_severity,
    }


def sparsity(model) -> float:
    zeros = total = 0
    for m in model.modules():
        if isinstance(m, (torch.nn.Conv1d, torch.nn.Linear)):
            zeros += int((m.weight == 0).sum())
            total += m.weight.numel()
    return zeros / total


def main() -> None:
    torch.set_num_threads(6)
    train, val, test = load_split("train"), load_split("val"), load_split("test")
    unknown = load_split("unknown")
    report: dict = {}

    print("baseline:")
    baseline, info = train_classifier(train, val, BASELINE_CHANNELS, epochs=10)
    torch.save(baseline.state_dict(), C.MODELS_DIR / "baseline.pt")
    report["baseline"] = {**info, **evaluate(baseline, test), "params": count_params(baseline)}

    print("student (дистилляция):")
    student, info = train_classifier(train, val, STUDENT_CHANNELS, epochs=16, teacher=baseline)
    torch.save(student.state_dict(), C.MODELS_DIR / "student.pt")
    report["student"] = {**info, **evaluate(student, test), "params": count_params(student)}

    print("student без дистилляции (для сравнения):")
    plain, info = train_classifier(train, val, STUDENT_CHANNELS, epochs=16)
    report["student_no_kd"] = {**info, **evaluate(plain, test), "params": count_params(plain)}

    print(f"pruned ({PRUNE_AMOUNT:.0%}):")
    from engine_diag.models import FaultCNN

    pruned = FaultCNN(BASELINE_CHANNELS)
    pruned.load_state_dict(baseline.state_dict())
    targets = [(m, "weight") for m in pruned.modules() if isinstance(m, (torch.nn.Conv1d, torch.nn.Linear))]
    prune.global_unstructured(targets, pruning_method=prune.L1Unstructured, amount=PRUNE_AMOUNT)
    before = evaluate(pruned, test)["accuracy"]
    pruned, info = train_classifier(train, val, BASELINE_CHANNELS, epochs=4, lr=5e-4, init=pruned)
    for m, name in targets:
        prune.remove(m, name)
    torch.save(pruned.state_dict(), C.MODELS_DIR / "pruned.pt")
    report["pruned"] = {**info, **evaluate(pruned, test), "params": count_params(pruned),
                        "sparsity": sparsity(pruned), "accuracy_before_finetune": before}

    print("autoencoder:")
    ae, info = train_autoencoder(train, val, epochs=20)
    torch.save(ae.state_dict(), C.MODELS_DIR / "autoencoder.pt")
    mean, std = load_norm()

    def score(split, mask=None):
        x = split.x if mask is None else split.x[mask]
        return reconstruction_error(ae, torch.from_numpy(normalize(x, mean, std))).mean(axis=1)

    s_val_normal = score(val, val.y == 0)
    threshold = float(np.quantile(s_val_normal, 0.99))
    s_test = score(test)
    s_unknown = score(unknown)
    is_fault = (test.y != 0).astype(int)
    normal_scores = s_test[test.y == 0]
    ae_report = {
        **info,
        "params": count_params(ae),
        "threshold_p99": threshold,
        "auroc_known_faults": float(roc_auc_score(is_fault, s_test)),
        "auroc_unknown_fault": float(roc_auc_score(
            np.r_[np.zeros(len(normal_scores)), np.ones(len(s_unknown))], np.r_[normal_scores, s_unknown])),
        "false_alarm_rate": float((normal_scores > threshold).mean()),
        "detection_rate_unknown": float((s_unknown > threshold).mean()),
        "detection_rate_by_class": {
            C.CLASSES[c]: float((s_test[test.y == c] > threshold).mean()) for c in range(1, C.N_CLASSES)
        },
    }
    # классификатор обязан отнести неизвестную неисправность к одному из своих классов
    xu = torch.from_numpy(normalize(unknown.x, mean, std))
    pred_u = predict_logits(baseline, xu).argmax(1).numpy()
    ae_report["classifier_on_unknown"] = {
        C.CLASSES[c]: float((pred_u == c).mean()) for c in range(C.N_CLASSES)
    }
    report["autoencoder"] = ae_report

    (C.MODELS_DIR / "meta.json").write_text(json.dumps({
        "version": "1.0.0",
        "classes": C.CLASSES,
        "sensors": C.SENSORS,
        "window": C.WINDOW,
        "sample_rate_hz": C.SAMPLE_RATE_HZ,
        "anomaly_threshold": threshold,
    }, indent=2), encoding="utf-8")
    (C.REPORTS_DIR / "training.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\nитог (тест):")
    for name in ("baseline", "student", "student_no_kd", "pruned"):
        r = report[name]
        print(f"  {name:14s} acc={r['accuracy']:.4f}  f1={r['macro_f1']:.4f}  params={r['params']}")
    print("  autoencoder   ", {k: v for k, v in ae_report.items() if k not in ("history",)})


if __name__ == "__main__":
    main()

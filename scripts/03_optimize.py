"""Шаг 3 конвейера: экспорт в ONNX, квантование INT8, проверка точности вариантов."""
from __future__ import annotations

import json

import numpy as np
import torch
from sklearn.metrics import f1_score

from engine_diag import config as C
from engine_diag.dataset import load_norm, load_split, normalize
from engine_diag.drift import build_reference
from engine_diag.models import BASELINE_CHANNELS, STUDENT_CHANNELS, ConvAutoencoder, FaultCNN
from engine_diag.optimize import (
    export_onnx,
    file_kb,
    make_session,
    quantize_int8,
    run,
    zipped_kb,
)


def load_cnn(name: str, channels) -> FaultCNN:
    m = FaultCNN(channels)
    m.load_state_dict(torch.load(C.MODELS_DIR / f"{name}.pt"))
    return m.eval()


def main() -> None:
    train, test = load_split("train"), load_split("test")
    mean, std = load_norm()
    x_test = normalize(test.x, mean, std)
    rng = np.random.default_rng(C.SEED)
    calib = normalize(train.x[rng.choice(len(train), 1024, replace=False)], mean, std)

    models = {
        "baseline": load_cnn("baseline", BASELINE_CHANNELS),
        "pruned": load_cnn("pruned", BASELINE_CHANNELS),
        "student": load_cnn("student", STUDENT_CHANNELS),
    }
    report: dict = {}
    for name, model in models.items():
        fp32 = C.MODELS_DIR / f"{name}_fp32.onnx"
        int8 = C.MODELS_DIR / f"{name}_int8.onnx"
        export_onnx(model, fp32)
        quantize_int8(fp32, int8, calib)
        with torch.no_grad():
            ref = model(torch.from_numpy(x_test[:2000])).numpy()
        for variant, path in (("fp32", fp32), ("int8", int8)):
            logits = run(make_session(path), x_test)
            pred = logits.argmax(1)
            report[f"{name}_{variant}"] = {
                "file": path.name,
                "accuracy": float((pred == test.y).mean()),
                "macro_f1": float(f1_score(test.y, pred, average="macro")),
                "size_kb": round(file_kb(path), 1),
                "zipped_kb": round(zipped_kb(path), 1),
                "max_abs_logit_diff_vs_pytorch": float(np.abs(logits[:2000] - ref).max()),
                "agreement_with_pytorch": float((logits[:2000].argmax(1) == ref.argmax(1)).mean()),
            }
            r = report[f"{name}_{variant}"]
            print(f"{name}_{variant:5s} acc={r['accuracy']:.4f} size={r['size_kb']:.1f} КБ "
                  f"zip={r['zipped_kb']:.1f} КБ  согласие с PyTorch={r['agreement_with_pytorch']:.4f}")

    ae = ConvAutoencoder()
    ae.load_state_dict(torch.load(C.MODELS_DIR / "autoencoder.pt"))
    ae_path = C.MODELS_DIR / "autoencoder_fp32.onnx"
    export_onnx(ae, ae_path, output_name="reconstruction")
    with torch.no_grad():
        ref = ae(torch.from_numpy(x_test[:512])).numpy()
    out = run(make_session(ae_path), x_test[:512])
    report["autoencoder_fp32"] = {
        "file": ae_path.name, "size_kb": round(file_kb(ae_path), 1),
        "max_abs_diff_vs_pytorch": float(np.abs(out - ref).max()),
    }
    print("autoencoder_fp32", report["autoencoder_fp32"])

    reference = build_reference(train.x, C.SENSORS)
    (C.MODELS_DIR / "drift_reference.json").write_text(json.dumps(reference), encoding="utf-8")
    (C.REPORTS_DIR / "optimization.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

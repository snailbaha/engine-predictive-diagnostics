"""Движок вывода для сервиса: нормализация, классификатор и автоэнкодер в ONNX Runtime.

Не зависит от PyTorch — в рабочем образе достаточно numpy и onnxruntime.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

INPUT_NAME = "window"


def _session(path: Path, threads: int) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


class DiagnosticEngine:
    def __init__(self, models_dir: Path, classifier: str = "student_int8.onnx",
                 autoencoder: str = "autoencoder_fp32.onnx", threads: int = 1):
        models_dir = Path(models_dir)
        self.meta = json.loads((models_dir / "meta.json").read_text(encoding="utf-8"))
        norm = json.loads((models_dir / "norm.json").read_text(encoding="utf-8"))
        self.mean = np.asarray(norm["mean"], dtype=np.float32).reshape(1, -1, 1)
        self.std = np.asarray(norm["std"], dtype=np.float32).reshape(1, -1, 1)
        self.classes: list[str] = self.meta["classes"]
        self.sensors: list[str] = self.meta["sensors"]
        self.window: int = self.meta["window"]
        self.threshold: float = self.meta["anomaly_threshold"]
        self.classifier_name = classifier
        self.clf = _session(models_dir / classifier, threads)
        self.ae = _session(models_dir / autoencoder, threads)

    def validate(self, windows: np.ndarray) -> None:
        if windows.ndim != 3 or windows.shape[1:] != (self.window, len(self.sensors)):
            raise ValueError(
                f"ожидается форма (N, {self.window}, {len(self.sensors)}), получено {windows.shape}")
        if not np.isfinite(windows).all():
            raise ValueError("во входных данных есть NaN или бесконечность")

    def predict(self, windows: np.ndarray) -> list[dict]:
        """windows: (N, WINDOW, N_SENSORS) в физических единицах."""
        windows = np.asarray(windows, dtype=np.float32)
        self.validate(windows)
        t0 = time.perf_counter()
        x = ((windows.transpose(0, 2, 1) - self.mean) / self.std).astype(np.float32)
        logits = self.clf.run(None, {INPUT_NAME: x})[0]
        recon = self.ae.run(None, {INPUT_NAME: x})[0]
        infer_ms = (time.perf_counter() - t0) * 1000.0

        z = logits - logits.max(axis=1, keepdims=True)
        probs = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
        err = ((recon - x) ** 2).mean(axis=2)          # (N, S)
        score = err.mean(axis=1)
        share = err / err.sum(axis=1, keepdims=True)
        results = []
        for i in range(len(windows)):
            k = int(probs[i].argmax())
            is_anomaly = bool(score[i] > self.threshold)
            if k == 0 and is_anomaly:
                status = "unknown_anomaly"   # классификатор считает нормой, автоэнкодер — нет
            elif k == 0:
                status = "ok"
            else:
                status = "fault"
            results.append({
                "status": status,
                "fault": self.classes[k],
                "confidence": round(float(probs[i, k]), 4),
                "probabilities": {c: round(float(p), 4) for c, p in zip(self.classes, probs[i], strict=True)},
                "anomaly_score": round(float(score[i]), 4),
                "anomaly_threshold": round(self.threshold, 4),
                "is_anomaly": is_anomaly,
                "sensor_contribution": {
                    s: round(float(v), 4) for s, v in zip(self.sensors, share[i], strict=True)},
                "inference_ms": round(infer_ms / len(windows), 4),
            })
        return results

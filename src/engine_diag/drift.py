"""Контроль дрейфа входных данных по индексу стабильности популяции (PSI).

Для каждого датчика сравнивается распределение средних по окну значений
в эталоне (обучающая выборка) и в последних N запросах сервиса.
Общепринятые пороги: PSI < 0,1 — стабильно; 0,1–0,25 — умеренный дрейф; > 0,25 — значимый.
"""
from __future__ import annotations

import json
from collections import deque
from pathlib import Path

import numpy as np

N_BINS = 10
EPS = 1e-4
PSI_WARN, PSI_ALERT = 0.1, 0.25


def build_reference(x: np.ndarray, sensors: list[str]) -> dict:
    """x: (N, N_SENSORS, WINDOW). Границы бинов — децили эталона."""
    means = x.mean(axis=2)
    edges = np.quantile(means, np.linspace(0, 1, N_BINS + 1)[1:-1], axis=0).T  # (S, N_BINS-1)
    return {"sensors": sensors, "edges": edges.tolist(), "expected": [1.0 / N_BINS] * N_BINS}


def psi(reference: dict, window_means: np.ndarray) -> np.ndarray:
    """window_means: (M, N_SENSORS). Возвращает PSI по каждому датчику."""
    edges = np.asarray(reference["edges"])
    expected = np.asarray(reference["expected"])
    out = np.zeros(edges.shape[0])
    for s in range(edges.shape[0]):
        counts = np.bincount(np.searchsorted(edges[s], window_means[:, s]), minlength=N_BINS)
        actual = np.clip(counts / max(len(window_means), 1), EPS, None)
        out[s] = float(np.sum((actual - expected) * np.log(actual / expected)))
    return out


class DriftMonitor:
    """Скользящий буфер последних окон и расчёт PSI по запросу."""

    def __init__(self, reference_path: Path, size: int = 500, min_samples: int = 100):
        self.reference = json.loads(Path(reference_path).read_text(encoding="utf-8"))
        self.buffer: deque[np.ndarray] = deque(maxlen=size)
        self.min_samples = min_samples

    def update(self, window: np.ndarray) -> None:
        """window: (WINDOW, N_SENSORS) в физических единицах."""
        self.buffer.append(window.mean(axis=0))

    def report(self) -> dict:
        n = len(self.buffer)
        if n < self.min_samples:
            return {"samples": n, "ready": False, "psi": {}, "status": "collecting"}
        values = psi(self.reference, np.stack(self.buffer))
        worst = float(values.max())
        status = "alert" if worst > PSI_ALERT else "warning" if worst > PSI_WARN else "ok"
        return {
            "samples": n, "ready": True, "status": status,
            "psi": {s: round(float(v), 4) for s, v in zip(self.reference["sensors"], values, strict=True)},
        }

"""Генерация, сохранение и загрузка наборов данных."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import config as C
from .simulator import UNKNOWN_ID, simulate


@dataclass
class Split:
    x: np.ndarray         # (N, N_SENSORS, WINDOW), физические единицы
    y: np.ndarray         # (N,) класс
    engine: np.ndarray    # (N,) тип двигателя
    regime: np.ndarray    # (N,) режим езды
    severity: np.ndarray  # (N,) выраженность неисправности

    def __len__(self) -> int:
        return len(self.y)


def make_split(n: int, rng: np.random.Generator, engine_probs=None, class_probs=None) -> Split:
    engine = rng.choice(len(C.ENGINES), size=n, p=engine_probs or C.TRAIN_ENGINE_PROBS)
    regime = rng.choice(len(C.REGIMES), size=n, p=C.REGIME_PROBS)
    y = rng.choice(C.N_CLASSES, size=n, p=class_probs or C.CLASS_PROBS)
    severity = np.where(y == 0, 0.0, rng.uniform(0.05, 1.0, n))
    x = simulate(engine, regime, y, severity, rng)
    return Split(x, y.astype(np.int64), engine.astype(np.int64), regime.astype(np.int64),
                 severity.astype(np.float32))


def make_unknown_split(n: int, rng: np.random.Generator) -> Split:
    """Неисправность, которой нет среди классов: заклинивший открытым термостат."""
    engine = rng.choice(len(C.ENGINES), size=n, p=[1 / 3] * 3)
    regime = rng.choice(2, size=n)  # город/трасса: при прогреве низкая температура нормальна
    severity = rng.uniform(0.3, 1.0, n)
    x = simulate(engine, regime, np.full(n, UNKNOWN_ID), severity, rng)
    return Split(x, np.full(n, -1, dtype=np.int64), engine.astype(np.int64),
                 regime.astype(np.int64), severity.astype(np.float32))


def save_split(split: Split, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, x=split.x, y=split.y, engine=split.engine,
                        regime=split.regime, severity=split.severity)


def load_split(name: str) -> Split:
    with np.load(C.DATA_DIR / f"{name}.npz") as d:
        return Split(d["x"], d["y"], d["engine"], d["regime"], d["severity"])


def compute_norm(x: np.ndarray) -> dict:
    mean = x.mean(axis=(0, 2))
    std = x.std(axis=(0, 2)) + 1e-6
    return {"sensors": C.SENSORS, "mean": mean.tolist(), "std": std.tolist()}


def load_norm() -> tuple[np.ndarray, np.ndarray]:
    stats = json.loads((C.MODELS_DIR / "norm.json").read_text(encoding="utf-8"))
    mean = np.asarray(stats["mean"], dtype=np.float32).reshape(1, -1, 1)
    std = np.asarray(stats["std"], dtype=np.float32).reshape(1, -1, 1)
    return mean, std


def normalize(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((x - mean) / std).astype(np.float32)


def build_all(seed: int = C.SEED) -> dict:
    """Сгенерировать все наборы и статистики нормализации."""
    rng = np.random.default_rng(seed)
    train = make_split(C.N_TRAIN, rng)
    val = make_split(C.N_VAL, rng)
    # тест: группы двигателей поровну, чтобы оценки по группам были одинаково точными
    test = make_split(C.N_TEST, rng, engine_probs=[1 / 3] * 3)
    unknown = make_unknown_split(2000, rng)
    for name, split in (("train", train), ("val", val), ("test", test), ("unknown", unknown)):
        save_split(split, C.DATA_DIR / f"{name}.npz")
    norm = compute_norm(train.x)
    C.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    (C.MODELS_DIR / "norm.json").write_text(json.dumps(norm, indent=2), encoding="utf-8")
    return {
        "train": len(train), "val": len(val), "test": len(test), "unknown": len(unknown),
        "class_share_train": np.bincount(train.y, minlength=C.N_CLASSES).tolist(),
        "engine_share_train": np.bincount(train.engine, minlength=3).tolist(),
    }

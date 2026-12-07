"""Контроль качества модели в CI: развёртываемая модель проверяется на свежих данных.

Если точность падает ниже порога или квантованная модель расходится с исходной,
сборка образа блокируется.
"""
import numpy as np
import pytest

from engine_diag import config as C
from engine_diag.dataset import make_split
from engine_diag.inference import DiagnosticEngine

MIN_ACCURACY = 0.90
MIN_INT8_AGREEMENT = 0.97
MAX_FALSE_ALARM = 0.05

pytestmark = pytest.mark.skipif(
    not (C.MODELS_DIR / "student_int8.onnx").exists(), reason="модели не собраны")


@pytest.fixture(scope="module")
def fresh():
    return make_split(3000, np.random.default_rng(2026), engine_probs=[1 / 3] * 3)


def _predict(engine: DiagnosticEngine, split):
    results = engine.predict(split.x.transpose(0, 2, 1))
    pred = np.array([C.CLASSES.index(r["fault"]) for r in results])
    anomaly = np.array([r["is_anomaly"] for r in results])
    return pred, anomaly


def test_deployed_model_accuracy(fresh):
    pred, _ = _predict(DiagnosticEngine(C.MODELS_DIR, "student_int8.onnx"), fresh)
    assert (pred == fresh.y).mean() >= MIN_ACCURACY


def test_int8_agrees_with_fp32(fresh):
    int8, _ = _predict(DiagnosticEngine(C.MODELS_DIR, "student_int8.onnx"), fresh)
    fp32, _ = _predict(DiagnosticEngine(C.MODELS_DIR, "student_fp32.onnx"), fresh)
    assert (int8 == fp32).mean() >= MIN_INT8_AGREEMENT


def test_anomaly_false_alarm_rate(fresh):
    _, anomaly = _predict(DiagnosticEngine(C.MODELS_DIR, "student_int8.onnx"), fresh)
    assert anomaly[fresh.y == 0].mean() <= MAX_FALSE_ALARM

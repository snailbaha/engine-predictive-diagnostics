import json

import numpy as np

from engine_diag import config as C
from engine_diag.dataset import make_split
from engine_diag.drift import PSI_ALERT, PSI_WARN, DriftMonitor, build_reference, psi


def _reference():
    s = make_split(3000, np.random.default_rng(0))
    return build_reference(s.x, C.SENSORS)


def test_psi_small_for_same_distribution():
    ref = _reference()
    fresh = make_split(1000, np.random.default_rng(1))
    assert psi(ref, fresh.x.mean(axis=2)).max() < PSI_WARN


def test_psi_large_for_shifted_sensor():
    ref = _reference()
    fresh = make_split(1000, np.random.default_rng(2))
    means = fresh.x.mean(axis=2)
    means[:, C.SENSORS.index("coolant_temp")] += 15.0   # датчик «уплыл» на 15 °C
    values = psi(ref, means)
    assert values[C.SENSORS.index("coolant_temp")] > PSI_ALERT
    assert values[C.SENSORS.index("rpm")] < PSI_WARN


def test_monitor_waits_for_enough_samples(tmp_path):
    path = tmp_path / "ref.json"
    path.write_text(json.dumps(_reference()), encoding="utf-8")
    mon = DriftMonitor(path, size=200, min_samples=50)
    fresh = make_split(60, np.random.default_rng(3))
    for w in fresh.x[:10]:
        mon.update(w.T)
    assert mon.report()["ready"] is False
    for w in fresh.x[10:]:
        mon.update(w.T)
    report = mon.report()
    assert report["ready"] is True
    assert set(report["psi"]) == set(C.SENSORS)

import numpy as np
import pytest

from engine_diag import config as C
from engine_diag.dataset import make_split
from engine_diag.simulator import simulate_one


def test_window_shape_and_finite():
    w = simulate_one("petrol_na", "city", "normal", seed=1)
    assert w.shape == (C.WINDOW, C.N_SENSORS)
    assert np.isfinite(w).all()


def test_deterministic_with_seed():
    a = simulate_one("diesel", "highway", "misfire", seed=7)
    b = simulate_one("diesel", "highway", "misfire", seed=7)
    assert np.array_equal(a, b)


@pytest.mark.parametrize("engine", C.ENGINES)
def test_physical_ranges(engine):
    for regime in C.REGIMES:
        w = simulate_one(engine, regime, "normal", seed=3)
        rpm, coolant, oil = w[:, 0], w[:, 3], w[:, 4]
        assert 400 < rpm.mean() < 6500
        assert 0 < coolant.mean() < 110
        assert 0.5 < oil.mean() < 6.0


def test_faults_shift_the_expected_sensor():
    rng = np.random.default_rng(0)
    s = make_split(4000, rng, engine_probs=[1 / 3] * 3)
    mean = lambda cls, sensor: s.x[s.y == C.CLASSES.index(cls), C.SENSORS.index(sensor)].mean()  # noqa: E731
    assert mean("overheating", "coolant_temp") > mean("normal", "coolant_temp") + 10
    assert mean("low_oil_pressure", "oil_pressure") < mean("normal", "oil_pressure") * 0.8
    assert mean("intake_leak", "fuel_trim") > mean("normal", "fuel_trim") + 3


def test_split_metadata_consistent():
    s = make_split(500, np.random.default_rng(1))
    assert len(s) == 500
    assert set(np.unique(s.y)) <= set(range(C.N_CLASSES))
    assert (s.severity[s.y == 0] == 0).all()
    assert (s.severity[s.y != 0] > 0).all()

import numpy as np

from engine_diag import config as C
from engine_diag.simulator import simulate_one
from engine_diag.stream import FADE, HOP, DemoStream, StreamRegistry


def test_long_trace_shape():
    trace = simulate_one("petrol_na", "city", "normal", seed=1, length=600)
    assert trace.shape == (600, C.N_SENSORS)
    assert np.isfinite(trace).all()


def test_default_window_unchanged_by_length_parameter():
    # обучающие данные не должны измениться: окно по умолчанию совпадает с прежним
    a = simulate_one("diesel", "highway", "misfire", seed=7)
    b = simulate_one("diesel", "highway", "misfire", seed=7, length=C.WINDOW)
    assert a.shape == (C.WINDOW, C.N_SENSORS)
    assert np.array_equal(a, b)


def test_consecutive_windows_overlap():
    stream = DemoStream(seed=3)
    w1 = stream.advance("petrol_na", "city", "normal", 0.7)
    w2 = stream.advance("petrol_na", "city", "normal", 0.7)
    assert w1.shape == w2.shape == (C.WINDOW, C.N_SENSORS)
    assert np.array_equal(w2[:-HOP], w1[HOP:])       # окно сдвинулось ровно на HOP отсчётов
    assert not np.array_equal(w2[-HOP:], w1[-HOP:])


def test_scenario_change_keeps_history_and_blends():
    stream = DemoStream(seed=5)
    for _ in range(3):
        before = stream.advance("petrol_na", "highway", "normal", 0.7)
    after = stream.advance("petrol_na", "highway", "overheating", 1.0)
    assert np.array_equal(after[:-HOP], before[HOP:])  # прошлое не переписывается
    temp = C.SENSORS.index("coolant_temp")
    # сразу после смены сценария скачка нет: сшивка плавная
    assert abs(after[-HOP, temp] - before[-1, temp]) < 6.0
    for _ in range((FADE + C.WINDOW) // HOP + 1):
        after = stream.advance("petrol_na", "highway", "overheating", 1.0)
    assert after[:, temp].mean() > before[:, temp].mean() + 10   # неисправность полностью вошла в окно


def test_stream_survives_trace_end():
    stream = DemoStream(seed=9)
    for _ in range(170):   # больше одной записи (1800 отсчётов / 12)
        w = stream.advance("diesel", "city", "normal", 0.7)
    assert np.isfinite(w).all()
    assert stream.seconds > 180


def test_registry_keeps_sessions_separate_and_bounded():
    reg = StreamRegistry(max_sessions=2)
    a = reg.get("a")
    assert reg.get("a") is a
    reg.get("b")
    reg.get("c")
    assert reg.get("a") is not a   # самая старая сессия вытеснена

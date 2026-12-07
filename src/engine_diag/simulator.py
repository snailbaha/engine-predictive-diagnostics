"""Симулятор телеметрии двигателя (OBD-II/CAN) с внедрением неисправностей.

Модель упрощённая, но физически мотивированная: связи между датчиками
(обороты -> давление масла, дроссель -> MAP -> MAF, нагрузка -> температура)
сохраняются, поэтому неисправность проявляется как нарушение этих связей,
а не как выход одного датчика за порог.

Все окна моделируются пакетно (векторизация по оси пакета).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import CLASSES, ENGINES, N_SENSORS, REGIMES, SAMPLE_RATE_HZ, UNKNOWN_FAULT, WINDOW

DT = 1.0 / SAMPLE_RATE_HZ
BURN_IN = 60  # шагов «разгона» модели до начала записи окна


@dataclass(frozen=True)
class EngineSpec:
    idle_rpm: float
    max_rpm: float
    displacement_l: float
    boost_max_kpa: float
    thermostat_c: float
    oil_base_bar: float
    oil_gain_bar_per_krpm: float
    throttled: bool


ENGINE_SPECS: dict[str, EngineSpec] = {
    "petrol_na": EngineSpec(800, 6200, 1.6, 0.0, 90.0, 1.0, 0.75, True),
    "petrol_turbo": EngineSpec(750, 6000, 1.4, 90.0, 95.0, 1.1, 0.80, True),
    "diesel": EngineSpec(850, 4500, 2.0, 130.0, 88.0, 1.3, 0.90, False),
}

FAULT_IDS = {name: i for i, name in enumerate(CLASSES)}
UNKNOWN_ID = len(CLASSES)  # служебный код «неизвестной» неисправности


def _spec_array(engine: np.ndarray, field: str) -> np.ndarray:
    values = np.array([getattr(ENGINE_SPECS[e], field) for e in ENGINES], dtype=np.float64)
    return values[engine]


def simulate(
    engine: np.ndarray,
    regime: np.ndarray,
    fault: np.ndarray,
    severity: np.ndarray,
    rng: np.random.Generator,
    length: int = WINDOW,
    nominal: bool = False,
) -> np.ndarray:
    """Смоделировать пакет окон.

    engine, regime, fault — целочисленные массивы (B,); severity — (B,) в [0, 1].
    fault: индексы CLASSES либо UNKNOWN_ID. Возвращает массив (B, N_SENSORS, WINDOW)
    в физических единицах, float32.
    """
    b = engine.shape[0]
    steps = BURN_IN + length   # length > WINDOW даёт непрерывную запись для потокового демо
    idle = _spec_array(engine, "idle_rpm")
    max_rpm = _spec_array(engine, "max_rpm")
    disp = _spec_array(engine, "displacement_l")
    boost_max = _spec_array(engine, "boost_max_kpa")
    t_set = _spec_array(engine, "thermostat_c") + rng.normal(0, 2.5, b)
    oil_base = _spec_array(engine, "oil_base_bar") * rng.uniform(0.88, 1.12, b)
    oil_gain = _spec_array(engine, "oil_gain_bar_per_krpm") * rng.uniform(0.88, 1.12, b)
    throttled = _spec_array(engine, "throttled") > 0.5

    city, highway, warmup = (regime == i for i in range(len(REGIMES)))
    is_fault = {name: fault == idx for name, idx in FAULT_IDS.items()}
    f_heat, f_oil = is_fault["overheating"], is_fault["low_oil_pressure"]
    f_leak, f_mis = is_fault["intake_leak"], is_fault["misfire"]
    f_thermo = fault == UNKNOWN_ID
    sev = severity.astype(np.float64)

    # --- начальные состояния -------------------------------------------------
    cruise_rpm = rng.uniform(2000, 3000, b) * np.where(engine == 2, 0.85, 1.0)
    thr_target = np.where(highway, rng.uniform(0.28, 0.55, b), rng.uniform(0.0, 0.3, b))
    thr = thr_target.copy()
    hold = rng.integers(5, 30, b)                       # шагов до смены цели дросселя
    rpm = np.where(highway, cruise_rpm, idle + 600 * thr)
    temp = np.where(warmup, rng.uniform(15, 65, b), t_set + rng.normal(0, 2.0, b))
    temp = np.where(f_heat, t_set + 2.0 + 24.0 * sev + rng.normal(0, 1.5, b), temp)
    temp = np.where(f_thermo, rng.uniform(52, 70, b), temp)
    trim_state = rng.normal(0, 1.0, b)
    dip = np.zeros(b)                                    # провал оборотов при пропуске
    idle_shift = np.where(f_leak & throttled, 10 + 190 * sev, 0.0)
    # индивидуальные особенности экземпляра: долговременная адаптация смеси и смещение датчика MAP
    trim_bias = rng.normal(0, 2.5, b)
    map_offset = rng.normal(0, 1.5, b)
    if nominal:
        # типовой экземпляр: параметры ровно по паспорту, без разброса между автомобилями.
        # Случайные числа выше всё равно израсходованы, поэтому обычный режим не меняется.
        t_set = _spec_array(engine, "thermostat_c")
        oil_base = _spec_array(engine, "oil_base_bar")
        oil_gain = _spec_array(engine, "oil_gain_bar_per_krpm")
        trim_bias = np.zeros(b)
        map_offset = np.zeros(b)
        temp = np.where(warmup | f_heat | f_thermo, temp, t_set)

    out = np.empty((b, N_SENSORS, length), dtype=np.float32)

    for step in range(steps):
        # --- водитель: кусочно-постоянная цель дросселя ----------------------
        hold -= 1
        change = hold <= 0
        if change.any():
            n = int(change.sum())
            new_city = np.where(rng.random(n) < 0.3, 0.0, rng.beta(1.6, 3.5, n) * 0.75)
            new_high = np.clip(rng.normal(0.42, 0.10, n), 0.15, 0.85)
            new_warm = rng.beta(1.2, 6.0, n) * 0.35
            new = np.select([city[change], highway[change]], [new_city, new_high], new_warm)
            thr_target[change] = new
            hold[change] = rng.integers(10, 45, n)
        thr += (thr_target - thr) * (DT / 0.4)
        thr = np.clip(thr + rng.normal(0, 0.004, b), 0.0, 1.0)

        # --- обороты ---------------------------------------------------------
        span = max_rpm - idle
        rpm_target = np.where(
            highway,
            cruise_rpm + 1400 * (thr - 0.42),
            idle + idle_shift + 0.62 * span * thr**0.8,
        )
        rpm += (rpm_target - rpm) * (DT / 1.2)
        rpm = np.clip(rpm, 0.75 * idle, max_rpm)

        # пропуски зажигания: случайные провалы оборотов, быстро затухающие
        p_mis = np.where(f_mis, 0.01 + 0.25 * sev, 0.0)
        hit = rng.random(b) < p_mis
        dip = dip * 0.55 + np.where(hit, (25 + 200 * sev) * rng.uniform(0.6, 1.4, b), 0.0)
        rpm_meas = rpm - dip

        # --- нагрузка --------------------------------------------------------
        load = np.clip(0.17 + 0.78 * thr - 0.05 * (rpm - idle) / span, 0.05, 1.0)
        load = np.where(f_mis, np.clip(load + 0.03 * sev + 0.02 * sev * rng.normal(0, 1, b), 0.05, 1), load)

        # --- впуск: MAP и MAF ------------------------------------------------
        spool = np.clip((rpm - 1500) / 1500, 0.0, 1.0)
        boost = boost_max * np.clip((thr - 0.45) / 0.45, 0.0, 1.0) * spool
        map_petrol = 30.0 + 70.0 * thr**0.6 + boost
        map_diesel = 100.0 + boost_max * np.clip(thr * 1.25, 0.0, 1.0) * np.clip((rpm - 1200) / 1300, 0, 1)
        map_true = np.where(throttled, map_petrol, map_diesel)
        maf = 0.85 * (disp / 1000.0) * (rpm_meas / 120.0) * (map_true * 1000.0 / (287.0 * 310.0)) * 1000.0

        # утечка во впуске: неучтённый воздух поднимает MAP на малом дросселе,
        # под наддувом давление, наоборот, теряется
        leak_vac = np.where(f_leak & throttled, (1.0 + 17.0 * sev) * (1.0 - thr) ** 2, 0.0)
        leak_boost = np.where(f_leak, (0.03 + 0.27 * sev) * (map_true - 100.0).clip(min=0.0), 0.0)
        map_meas = map_true + map_offset + leak_vac - leak_boost
        maf = np.where(f_leak & ~throttled, maf * (1.0 + 0.01 + 0.09 * sev), maf)
        map_meas = map_meas + np.where(f_mis, (0.3 + 3.7 * sev) * rng.normal(0, 1, b), 0.0)

        # --- топливная коррекция --------------------------------------------
        trim_state = 0.9 * trim_state + rng.normal(0, 0.6, b)
        trim = (trim_state + trim_bias) * np.where(throttled, 1.0, 0.5)
        trim = trim + np.where(f_leak & throttled, (1.5 + 20.0 * sev) * (1.0 - 0.7 * load), 0.0)
        trim = trim + np.where(f_leak & ~throttled, (0.5 + 8.5 * sev) * load, 0.0)
        trim = trim + np.where(f_mis, (1.0 + 10.0 * sev) * np.sin(step * 0.9 + sev * 10.0), 0.0)

        # --- температура охлаждающей жидкости --------------------------------
        target = t_set + 4.0 * (load - 0.4)
        warming = temp < target - 1.0
        rate = np.where(warming, (0.12 + 0.35 * load), (target - temp) / 40.0)
        rate = np.where(f_heat, 0.02 + (0.05 + 0.25 * sev) * load, rate)
        rate = np.where(f_thermo, (60.0 + 10.0 * load - temp) / 30.0, rate)
        temp = np.clip(temp + rate * DT, -10.0, 135.0)

        # --- давление масла --------------------------------------------------
        visc = 1.0 + 0.006 * (90.0 - temp)
        oil = np.minimum((oil_base + oil_gain * rpm_meas / 1000.0) * visc, 5.6)
        oil = np.where(f_oil, oil * (1.0 - (0.05 + 0.55 * sev)) * (1.0 - 0.002 * (temp - 90.0).clip(min=0)), oil)

        if step >= BURN_IN:
            k = step - BURN_IN
            out[:, 0, k] = rpm_meas + rng.normal(0, 9.0, b)
            out[:, 1, k] = load * 100.0 + rng.normal(0, 1.0, b)
            out[:, 2, k] = np.clip(thr * 100.0 + rng.normal(0, 0.5, b), 0.0, 100.0)
            out[:, 3, k] = temp + rng.normal(0, 0.3, b)
            out[:, 4, k] = oil + rng.normal(0, 0.05, b)
            out[:, 5, k] = map_meas + rng.normal(0, 0.7, b)
            out[:, 6, k] = maf * (1.0 + rng.normal(0, 0.02, b))
            out[:, 7, k] = trim + rng.normal(0, 0.8, b)
    return out


def simulate_one(
    engine: str = "petrol_na",
    regime: str = "city",
    fault: str = "normal",
    severity: float = 0.7,
    seed: int | None = None,
    length: int = WINDOW,
    nominal: bool = False,
) -> np.ndarray:
    """Одна запись (length, N_SENSORS): окно по умолчанию или длинная непрерывная запись."""
    rng = np.random.default_rng(seed)
    fault_id = UNKNOWN_ID if fault == UNKNOWN_FAULT else FAULT_IDS[fault]
    x = simulate(
        np.array([ENGINES.index(engine)]),
        np.array([REGIMES.index(regime)]),
        np.array([fault_id]),
        np.array([severity]),
        rng,
        length=length,
        nominal=nominal,
    )
    return x[0].T.copy()

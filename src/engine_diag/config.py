"""Общие константы проекта: датчики, классы, размеры окна, пути."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

SEED = 42

# --- сигнал -----------------------------------------------------------------
SAMPLE_RATE_HZ = 10          # частота опроса OBD-II
WINDOW = 128                 # отсчётов в окне (12,8 с)
SENSORS = [
    "rpm",            # обороты коленвала, об/мин
    "engine_load",    # расчётная нагрузка, %
    "throttle",       # положение дросселя / педали, %
    "coolant_temp",   # температура охлаждающей жидкости, °C
    "oil_pressure",   # давление масла, бар
    "map",            # давление во впускном коллекторе, кПа
    "maf",            # массовый расход воздуха, г/с
    "fuel_trim",      # краткосрочная топливная коррекция, %
]
SENSOR_LABELS_RU = [
    "Обороты", "Нагрузка", "Дроссель", "Темп. ОЖ",
    "Давл. масла", "MAP", "MAF", "Топл. коррекция",
]
N_SENSORS = len(SENSORS)

# --- классы -----------------------------------------------------------------
CLASSES = ["normal", "overheating", "low_oil_pressure", "intake_leak", "misfire"]
CLASS_LABELS_RU = [
    "Норма", "Перегрев", "Низкое давление масла", "Утечка во впуске", "Пропуски зажигания",
]
N_CLASSES = len(CLASSES)
UNKNOWN_FAULT = "thermostat_stuck_open"   # не входит в обучение классификатора

# --- группы для анализа справедливости --------------------------------------
ENGINES = ["petrol_na", "petrol_turbo", "diesel"]
ENGINE_LABELS_RU = ["Бензин атмосферный", "Бензин турбо", "Дизель"]
REGIMES = ["city", "highway", "warmup"]
REGIME_LABELS_RU = ["Город", "Трасса", "Прогрев"]

# доли в обучающей выборке: дизель намеренно недопредставлен
TRAIN_ENGINE_PROBS = [0.55, 0.30, 0.15]
CLASS_PROBS = [0.40, 0.15, 0.15, 0.15, 0.15]
REGIME_PROBS = [0.45, 0.35, 0.20]

N_TRAIN, N_VAL, N_TEST = 30_000, 6_000, 12_000

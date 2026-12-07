"""Непрерывный поток телеметрии для демонстрации.

В отличие от независимых окон, поток ведёт одну длинную запись и сдвигает по ней
окно, как это происходит в автомобиле: соседние окна перекрываются, графики
движутся плавно. При смене сценария (двигатель, режим, неисправность, выраженность)
новая запись плавно сшивается со старой, поэтому неисправность постепенно
«входит» в окно, а диагноз меняется за несколько шагов.
"""
from __future__ import annotations

from collections import OrderedDict

import numpy as np

from .config import SAMPLE_RATE_HZ, WINDOW
from .simulator import simulate_one

TRACE = 1800        # отсчётов в одной записи: 3 минуты при 10 Гц
FADE = 30           # отсчётов на сшивку записей: 3 секунды
HOP = 12            # сдвиг окна за шаг: 1,2 секунды
MAX_SESSIONS = 32


class DemoStream:
    """Скользящее окно по непрерывной записи одного «автомобиля»."""

    def __init__(self, seed: int | None = None):
        self._rng = np.random.default_rng(seed)
        self._scenario: tuple | None = None
        self._trace: np.ndarray | None = None
        self._next = 0                      # индекс следующего непрочитанного отсчёта записи
        self._buf: np.ndarray | None = None  # последние WINDOW отсчётов
        self.samples = 0                    # всего отсчётов выдано с начала потока

    def _new_trace(self, scenario: tuple) -> None:
        engine, regime, fault, severity = scenario
        # nominal=True: демо ведётся на типовом экземпляре. У экземпляра с сильным индивидуальным
        # отклонением (например, топливная коррекция +5 %) модель может всю запись показывать ложную
        # «утечку во впуске»; такие случаи учтены в тестовой выборке, а не в демонстрации.
        new = simulate_one(engine, regime, fault, severity, seed=int(self._rng.integers(2**31)), length=TRACE,
                           nominal=True)
        if self._trace is not None:
            # продолжение старой записи плавно переходит в начало новой
            tail = self._trace[self._next:self._next + FADE]
            if len(tail) < FADE:
                last = tail[-1:] if len(tail) else self._buf[-1:]
                tail = np.concatenate([tail, np.repeat(last, FADE - len(tail), axis=0)])
            w = np.linspace(0.0, 1.0, FADE, dtype=np.float32)[:, None]
            new[:FADE] = (1.0 - w) * tail + w * new[:FADE]
        self._trace, self._next, self._scenario = new, 0, scenario

    def advance(self, engine: str, regime: str, fault: str, severity: float, hop: int = HOP) -> np.ndarray:
        """Сдвинуть окно на hop отсчётов и вернуть его: массив (WINDOW, N_SENSORS)."""
        scenario = (engine, regime, fault, round(float(severity), 2))
        if scenario != self._scenario or self._next + hop > TRACE:
            self._new_trace(scenario)
        if self._buf is None:
            self._buf = self._trace[:WINDOW].copy()
            self._next = WINDOW
            self.samples = WINDOW
            return self._buf.copy()
        chunk = self._trace[self._next:self._next + hop]
        self._next += hop
        self.samples += hop
        self._buf = np.concatenate([self._buf[hop:], chunk])
        return self._buf.copy()

    @property
    def seconds(self) -> float:
        return self.samples / SAMPLE_RATE_HZ


class StreamRegistry:
    """Потоки по идентификатору сессии; старые вытесняются."""

    def __init__(self, max_sessions: int = MAX_SESSIONS):
        self._streams: OrderedDict[str, DemoStream] = OrderedDict()
        self._max = max_sessions

    def get(self, session: str) -> DemoStream:
        stream = self._streams.pop(session, None) or DemoStream()
        self._streams[session] = stream
        while len(self._streams) > self._max:
            self._streams.popitem(last=False)
        return stream

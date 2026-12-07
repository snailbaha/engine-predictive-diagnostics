"""REST API сервиса диагностики (FastAPI) с метриками Prometheus и контролем дрейфа.

Переменные окружения:
    MODELS_DIR   каталог с моделями (по умолчанию ./models)
    CLASSIFIER   файл классификатора (по умолчанию student_int8.onnx)
    ORT_THREADS  число потоков ONNX Runtime (по умолчанию 1 — профиль Edge)
"""
from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import psutil
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, Field

from .. import __version__
from ..config import CLASSES, ENGINES, N_SENSORS, REGIMES, ROOT, UNKNOWN_FAULT, WINDOW
from ..drift import DriftMonitor
from ..inference import DiagnosticEngine
from ..simulator import simulate_one
from ..stream import StreamRegistry

STATIC = Path(__file__).parent / "static"
MAX_BATCH = 256


class PredictRequest(BaseModel):
    window: list[list[float]] = Field(
        ..., min_length=WINDOW, max_length=WINDOW,
        description=f"{WINDOW} отсчётов по {N_SENSORS} датчиков в физических единицах")
    vehicle_id: str | None = Field(None, max_length=64)


class BatchRequest(BaseModel):
    windows: list[list[list[float]]] = Field(..., min_length=1, max_length=MAX_BATCH)


def create_app(models_dir: Path | None = None, classifier: str | None = None,
               threads: int | None = None) -> FastAPI:
    models_dir = Path(models_dir or os.getenv("MODELS_DIR", ROOT / "models"))
    classifier = classifier or os.getenv("CLASSIFIER", "student_int8.onnx")
    threads = threads or int(os.getenv("ORT_THREADS", "1"))

    registry = CollectorRegistry()
    m_requests = Counter("diag_http_requests_total", "HTTP-запросы", ["path", "status"], registry=registry)
    m_latency = Histogram(
        "diag_http_request_seconds", "Время обработки HTTP-запроса", ["path"], registry=registry,
        buckets=(0.0005, 0.001, 0.002, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 1.0))
    m_infer = Histogram(
        "diag_inference_seconds", "Время вывода модели на одно окно", registry=registry,
        buckets=(0.0001, 0.00025, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.05))
    m_pred = Counter("diag_predictions_total", "Предсказания по классам", ["fault"], registry=registry)
    m_anom = Counter("diag_anomalies_total", "Окна с превышением порога аномальности", registry=registry)
    m_score = Histogram(
        "diag_anomaly_score", "Оценка аномальности", registry=registry,
        buckets=(0.02, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 6.4))
    m_psi = Gauge("diag_drift_psi", "PSI входных данных по датчикам", ["sensor"], registry=registry)
    m_cpu = Gauge("diag_process_cpu_percent", "Загрузка CPU процессом, %", registry=registry)
    m_rss = Gauge("diag_process_memory_mb", "Память процесса (RSS), МБ", registry=registry)
    m_info = Gauge("diag_model_info", "Версия модели", ["version", "classifier"], registry=registry)

    state: dict = {}
    streams = StreamRegistry()
    process = psutil.Process()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        state["engine"] = DiagnosticEngine(models_dir, classifier=classifier, threads=threads)
        state["drift"] = DriftMonitor(models_dir / "drift_reference.json")
        m_info.labels(version=state["engine"].meta["version"], classifier=classifier).set(1)
        process.cpu_percent(None)
        yield
        state.clear()

    app = FastAPI(title="Engine Predictive Diagnostics API", version=__version__, lifespan=lifespan)

    @app.middleware("http")
    async def metrics_middleware(request: Request, call_next):
        t0 = time.perf_counter()
        response = await call_next(request)
        route = request.scope.get("route")
        path = getattr(route, "path", "unmatched")
        m_requests.labels(path=path, status=str(response.status_code)).inc()
        m_latency.labels(path=path).observe(time.perf_counter() - t0)
        return response

    def _predict(windows: np.ndarray) -> list[dict]:
        engine: DiagnosticEngine = state["engine"]
        try:
            results = engine.predict(windows)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        for window, r in zip(windows, results, strict=True):
            state["drift"].update(window)
            m_infer.observe(r["inference_ms"] / 1000.0)
            m_pred.labels(fault=r["fault"]).inc()
            m_score.observe(r["anomaly_score"])
            if r["is_anomaly"]:
                m_anom.inc()
        return results

    def _to_array(data) -> np.ndarray:
        try:
            return np.asarray(data, dtype=np.float32)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="окна должны быть прямоугольными массивами") from exc

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/ready")
    def ready():
        if "engine" not in state:
            raise HTTPException(status_code=503, detail="модель не загружена")
        return {"status": "ready", "classifier": state["engine"].classifier_name}

    @app.get("/model")
    def model_info():
        engine: DiagnosticEngine = state["engine"]
        return {**engine.meta, "classifier": engine.classifier_name, "threads": threads,
                "service_version": __version__}

    @app.post("/predict")
    def predict(req: PredictRequest):
        arr = _to_array(req.window)
        if arr.ndim != 2:
            raise HTTPException(status_code=422, detail="окно должно быть двумерным массивом")
        result = _predict(arr[None])[0]
        result["vehicle_id"] = req.vehicle_id
        return result

    @app.post("/predict/batch")
    def predict_batch(req: BatchRequest):
        return {"results": _predict(_to_array(req.windows))}

    @app.get("/drift")
    def drift():
        return state["drift"].report()

    @app.get("/metrics")
    def metrics():
        report = state["drift"].report()
        for sensor, value in report["psi"].items():
            m_psi.labels(sensor=sensor).set(value)
        m_cpu.set(process.cpu_percent(None))
        m_rss.set(process.memory_info().rss / 1e6)
        return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)

    @app.get("/demo/step")
    def demo_step(
        engine: str = Query("petrol_na", pattern="^(" + "|".join(ENGINES) + ")$"),
        regime: str = Query("city", pattern="^(" + "|".join(REGIMES) + ")$"),
        fault: str = Query("normal", pattern="^(" + "|".join([*CLASSES, UNKNOWN_FAULT]) + ")$"),
        severity: float = Query(0.7, ge=0.0, le=1.0),
    ):
        """Демо: сгенерировать окно симулятором и сразу продиагностировать его."""
        window = simulate_one(engine, regime, fault, severity)
        result = _predict(window[None])[0]
        return {"window": np.round(window, 3).tolist(), "result": result}

    @app.get("/demo/stream")
    def demo_stream(
        session: str = Query("default", min_length=1, max_length=64, pattern="^[A-Za-z0-9_-]+$"),
        engine: str = Query("petrol_na", pattern="^(" + "|".join(ENGINES) + ")$"),
        regime: str = Query("city", pattern="^(" + "|".join(REGIMES) + ")$"),
        fault: str = Query("normal", pattern="^(" + "|".join([*CLASSES, UNKNOWN_FAULT]) + ")$"),
        severity: float = Query(0.7, ge=0.0, le=1.0),
    ):
        """Демо: непрерывный поток. Каждый вызов сдвигает окно на 1,2 с по одной записи."""
        stream = streams.get(session)
        window = stream.advance(engine, regime, fault, severity)
        result = _predict(window[None])[0]
        return {"window": np.round(window, 3).tolist(), "result": result, "stream_seconds": round(stream.seconds, 1)}

    @app.get("/", include_in_schema=False)
    def dashboard():
        return FileResponse(STATIC / "index.html")

    return app


app = create_app()

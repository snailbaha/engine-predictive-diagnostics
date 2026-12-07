import pytest
from fastapi.testclient import TestClient

from engine_diag import config as C
from engine_diag.api.app import create_app
from engine_diag.simulator import simulate_one

pytestmark = pytest.mark.skipif(
    not (C.MODELS_DIR / "student_int8.onnx").exists(), reason="модели не собраны (scripts/run_pipeline.py)")


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app()) as c:
        yield c


def test_health_and_ready(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/ready").json()["status"] == "ready"


def test_model_info(client):
    info = client.get("/model").json()
    assert info["classes"] == C.CLASSES
    assert info["window"] == C.WINDOW


def test_predict_normal_window(client):
    window = simulate_one("petrol_na", "highway", "normal", seed=11).tolist()
    r = client.post("/predict", json={"window": window, "vehicle_id": "test-1"})
    assert r.status_code == 200
    body = r.json()
    assert body["fault"] == "normal"
    assert body["status"] == "ok"
    assert abs(sum(body["probabilities"].values()) - 1.0) < 1e-2
    assert set(body["sensor_contribution"]) == set(C.SENSORS)
    assert body["vehicle_id"] == "test-1"


@pytest.mark.parametrize("fault", C.CLASSES[1:])
def test_predict_detects_strong_fault(client, fault):
    window = simulate_one("petrol_na", "city", fault, severity=1.0, seed=5).tolist()
    body = client.post("/predict", json={"window": window}).json()
    assert body["fault"] == fault
    assert body["status"] == "fault"


def test_predict_rejects_wrong_length(client):
    window = simulate_one(seed=1).tolist()[:50]
    assert client.post("/predict", json={"window": window}).status_code == 422


def test_predict_rejects_wrong_sensor_count(client):
    window = [row[:5] for row in simulate_one(seed=1).tolist()]
    assert client.post("/predict", json={"window": window}).status_code == 422


def test_batch(client):
    windows = [simulate_one(seed=i).tolist() for i in range(4)]
    r = client.post("/predict/batch", json={"windows": windows})
    assert r.status_code == 200
    assert len(r.json()["results"]) == 4


def test_demo_step_and_validation(client):
    r = client.get("/demo/step", params={"engine": "diesel", "fault": "overheating", "severity": 0.9})
    assert r.status_code == 200
    assert len(r.json()["window"]) == C.WINDOW
    assert client.get("/demo/step", params={"engine": "rocket"}).status_code == 422


def test_demo_stream_is_continuous(client):
    params = {"session": "t1", "engine": "petrol_na", "regime": "highway", "fault": "normal"}
    first = client.get("/demo/stream", params=params).json()
    second = client.get("/demo/stream", params=params).json()
    assert len(first["window"]) == C.WINDOW
    assert second["window"][:-12] == first["window"][12:]
    assert second["stream_seconds"] > first["stream_seconds"]
    assert client.get("/demo/stream", params={"session": "bad id!"}).status_code == 422


def test_metrics_exposed(client):
    client.get("/demo/step")
    text = client.get("/metrics").text
    for name in ("diag_http_requests_total", "diag_inference_seconds_bucket",
                 "diag_predictions_total", "diag_process_memory_mb", "diag_model_info"):
        assert name in text


def test_drift_endpoint(client):
    body = client.get("/drift").json()
    assert "status" in body and "samples" in body


def test_dashboard_served(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "Диагностика двигателя" in r.text

"""Нагрузочный тест REST API: сквозная задержка и пропускная способность сервиса.

Поднимает uvicorn в отдельном процессе (1 рабочий процесс, 1 поток ONNX Runtime —
как в контейнере с лимитом 1 CPU) и шлёт запросы /predict с разным числом
одновременных клиентов. В отличие от 04_benchmark.py, здесь в задержку входят
HTTP, разбор JSON, проверка входа, оба вывода (классификатор и автоэнкодер) и метрики.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests

from engine_diag import config as C
from engine_diag.simulator import simulate_one

PORT = 8765
URL = f"http://127.0.0.1:{PORT}"
N_REQUESTS = 1500


def wait_ready(timeout: float = 30.0) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if requests.get(f"{URL}/ready", timeout=1).status_code == 200:
                return
        except requests.RequestException:
            time.sleep(0.3)
    raise RuntimeError("сервис не поднялся")


def worker(payloads: list[bytes]) -> list[float]:
    s = requests.Session()
    lat = []
    for body in payloads:
        t = time.perf_counter()
        r = s.post(f"{URL}/predict", data=body, headers={"Content-Type": "application/json"}, timeout=10)
        lat.append((time.perf_counter() - t) * 1000)
        assert r.status_code == 200
    return lat


def main() -> None:
    env = {**os.environ, "ORT_THREADS": "1", "CLASSIFIER": "student_int8.onnx"}
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "engine_diag.api.app:app", "--host", "127.0.0.1",
         "--port", str(PORT), "--log-level", "warning"],
        env=env, cwd=C.ROOT)
    try:
        wait_ready()
        faults = [*C.CLASSES]
        bodies = [json.dumps({"window": simulate_one(C.ENGINES[i % 3], C.REGIMES[i % 3], faults[i % 5],
                                                     seed=i).round(3).tolist()}).encode()
                  for i in range(100)]
        worker(bodies)  # прогрев
        report = {"requests": N_REQUESTS, "payload_bytes": len(bodies[0]), "concurrency": {}}
        for conc in (1, 4, 16):
            per = N_REQUESTS // conc
            chunks = [[bodies[(k * per + i) % len(bodies)] for i in range(per)] for k in range(conc)]
            t0 = time.perf_counter()
            with ThreadPoolExecutor(conc) as pool:
                lat = np.concatenate(list(pool.map(worker, chunks)))
            wall = time.perf_counter() - t0
            report["concurrency"][str(conc)] = {
                "rps": float(len(lat) / wall),
                "p50_ms": float(np.percentile(lat, 50)),
                "p95_ms": float(np.percentile(lat, 95)),
                "p99_ms": float(np.percentile(lat, 99)),
            }
            r = report["concurrency"][str(conc)]
            print(f"клиентов {conc:2d}: {r['rps']:.0f} запр/с  p50={r['p50_ms']:.2f}  "
                  f"p95={r['p95_ms']:.2f}  p99={r['p99_ms']:.2f} мс")
        metrics = requests.get(f"{URL}/metrics", timeout=5).text
        for line in metrics.splitlines():
            if line.startswith("diag_process_memory_mb"):
                report["service_rss_mb"] = float(line.split()[-1])
            if line.startswith("diag_inference_seconds_sum"):
                infer_sum = float(line.split()[-1])
            if line.startswith("diag_inference_seconds_count"):
                infer_count = float(line.split()[-1])
        report["mean_model_inference_ms"] = infer_sum / infer_count * 1000
        print(f"память сервиса: {report['service_rss_mb']:.0f} МБ, "
              f"вывод моделей в среднем {report['mean_model_inference_ms']:.3f} мс")
        (C.REPORTS_DIR / "loadtest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    finally:
        server.terminate()
        server.wait(timeout=10)


if __name__ == "__main__":
    main()

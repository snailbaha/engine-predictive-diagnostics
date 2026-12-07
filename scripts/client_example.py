"""Пример клиента: сформировать окно телеметрии и отправить его в POST /predict.

    python scripts/client_example.py --fault misfire --severity 0.8
"""
from __future__ import annotations

import argparse
import json

import requests

from engine_diag import config as C
from engine_diag.simulator import simulate_one


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--engine", default="petrol_na", choices=C.ENGINES)
    parser.add_argument("--regime", default="city", choices=C.REGIMES)
    parser.add_argument("--fault", default="normal", choices=[*C.CLASSES, C.UNKNOWN_FAULT])
    parser.add_argument("--severity", type=float, default=0.7)
    args = parser.parse_args()

    window = simulate_one(args.engine, args.regime, args.fault, args.severity)
    response = requests.post(f"{args.url}/predict",
                             json={"window": window.round(3).tolist(), "vehicle_id": "demo-car"}, timeout=10)
    response.raise_for_status()
    print(json.dumps(response.json(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

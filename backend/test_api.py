"""
Backend tests: call every REST endpoint in-process with FastAPI's TestClient.

Run from the repository root: python backend/test_api.py   (exit code 1 if any check fails)
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient  # noqa: E402

from backend.api import app  # noqa: E402

REPORT_FILE = Path(__file__).resolve().parents[1] / "artifacts" / "backend_test_report.txt"
TYPICAL = {"Engine rpm": 748.0, "Lub oil pressure": 3.16, "Fuel pressure": 6.19,
           "Coolant pressure": 2.17, "lub oil temp": 76.82, "Coolant temp": 78.34}
SLOW_ENGINE = {**TYPICAL, "Engine rpm": 450.0}
HEALTHY_ENGINE = {**TYPICAL, "Engine rpm": 1000.0, "Fuel pressure": 3.0}


def main() -> int:
    client = TestClient(app)
    results: list[tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str) -> None:
        results.append((name, ok, detail))

    r = client.get("/health")
    check("GET /health returns 200 with the model loaded", r.status_code == 200 and r.json()["model_loaded"], r.text)

    r = client.get("/model-info")
    info = r.json()
    check("GET /model-info lists six features and the selected model",
          r.status_code == 200 and len(info["features"]) == 6 and "selected_model" in info,
          f"{info.get('selected_model')}, test F1 {info.get('test_f1')}")

    r = client.post("/predict", json=SLOW_ENGINE)
    check("POST /predict, typical engine at 450 rpm -> 1 (maintenance)",
          r.status_code == 200 and r.json()["prediction"] == 1, r.text)

    r = client.post("/predict", json=HEALTHY_ENGINE)
    check("POST /predict, 1000 rpm and fuel pressure 3.0 -> 0 (normal)",
          r.status_code == 200 and r.json()["prediction"] == 0, r.text)

    r = client.post("/predict", json={**TYPICAL, "Engine rpm": -10})
    check("POST /predict rejects a negative RPM with 422", r.status_code == 422, f"status {r.status_code}")

    r = client.post("/predict", json={k: v for k, v in TYPICAL.items() if k != "Fuel pressure"})
    check("POST /predict rejects a missing sensor with 422", r.status_code == 422, f"status {r.status_code}")

    lines = [f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}" for name, ok, detail in results]
    passed = sum(ok for _, ok, _ in results)
    lines.append(f"\n{passed}/{len(results)} backend checks passed")
    print("\n".join(lines))
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())

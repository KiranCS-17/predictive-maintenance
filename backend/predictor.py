"""
Backend service layer: the only code that touches the trained model.

Loads models/best_model.joblib once, scores a set of sensor readings and returns the decision.
Used by the REST API (backend/api.py) and, when no API is running, directly by the frontend.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_FILE = PROJECT_ROOT / "models" / "best_model.joblib"
EXPERIMENT_LOG_FILE = PROJECT_ROOT / "artifacts" / "experiment_log.json"

THRESHOLD = 0.5
LABELS = {0: "Operating normally", 1: "Maintenance recommended"}


@lru_cache(maxsize=1)
def load_model():
    if not MODEL_FILE.exists():
        raise FileNotFoundError(f"Trained model not found at {MODEL_FILE}; run the training pipeline first.")
    return joblib.load(MODEL_FILE)


def feature_names() -> list[str]:
    """Sensor columns in the order the model was trained on."""
    return list(load_model().feature_names_in_)


def predict(readings: dict[str, float]) -> dict:
    """Score one engine. `readings` maps each sensor name to its value."""
    features = feature_names()
    missing = [f for f in features if f not in readings]
    if missing:
        raise ValueError(f"Missing sensor readings: {missing}")
    row = pd.DataFrame([{f: float(readings[f]) for f in features}])
    probability = float(load_model().predict_proba(row)[0, 1])
    prediction = int(probability >= THRESHOLD)
    return {
        "prediction": prediction,
        "label": LABELS[prediction],
        "probability_maintenance": round(probability, 4),
        "threshold": THRESHOLD,
    }


def model_info() -> dict:
    """Which model is deployed and how it scored, read from the experiment log."""
    info = {"model_file": MODEL_FILE.relative_to(PROJECT_ROOT).as_posix(), "features": feature_names(),
            "threshold": THRESHOLD}
    if EXPERIMENT_LOG_FILE.exists():
        log = json.loads(EXPERIMENT_LOG_FILE.read_text(encoding="utf-8"))
        winner = log["winner"]
        info.update(
            selected_model=log["selected_model"],
            best_params=winner["best_params"],
            test_f1=round(winner["test_f1"], 4),
            test_recall=round(winner["test_recall"], 4),
            test_precision=round(winner["test_precision"], 4),
            trained_utc=log["timestamp_utc"],
        )
    return info

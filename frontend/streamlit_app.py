"""
Frontend layer: Streamlit user interface. Contains no model code; every prediction comes from the backend.

Two ways of reaching the backend:
  * BACKEND_URL set (GitHub Codespaces, both services running): POST to the REST API, e.g. http://localhost:8000
  * BACKEND_URL not set (Streamlit Community Cloud, one process): import the backend service layer directly

Run from the repository root:  streamlit run frontend/streamlit_app.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

BACKEND_URL = os.environ.get("BACKEND_URL", "").rstrip("/")

# sensor: (default = training median, minimum, maximum, step, unit) - limits match the API's validation
SENSORS = {
    "Engine rpm": (748.0, 0.0, 4000.0, 10.0, "rpm"),
    "Lub oil pressure": (3.16, 0.0, 30.0, 0.1, "bar"),
    "Fuel pressure": (6.19, 0.0, 50.0, 0.1, "bar"),
    "Coolant pressure": (2.17, 0.0, 30.0, 0.1, "bar"),
    "lub oil temp": (76.82, 0.0, 250.0, 0.5, "°C"),
    "Coolant temp": (78.34, 0.0, 250.0, 0.5, "°C"),
}


def backend_predict(readings: dict[str, float]) -> dict:
    if BACKEND_URL:
        response = requests.post(f"{BACKEND_URL}/predict", json=readings, timeout=15)
        response.raise_for_status()
        return response.json()
    from backend import predictor

    return predictor.predict(readings)


def backend_model_info() -> dict:
    if BACKEND_URL:
        response = requests.get(f"{BACKEND_URL}/model-info", timeout=15)
        response.raise_for_status()
        return response.json()
    from backend import predictor

    return predictor.model_info()


st.set_page_config(page_title="Engine Predictive Maintenance", layout="wide")
st.title("Predictive Maintenance - Engine Health Check")
st.markdown(
    "Enter the six sensor readings of one engine. The model answers **1 - Maintenance recommended** or "
    "**0 - Operating normally**."
)

with st.sidebar:
    st.header("Backend connection")
    st.write(f"REST API at `{BACKEND_URL}`" if BACKEND_URL else "Embedded backend (same process)")
    try:
        info = backend_model_info()
        st.metric("Deployed model", info.get("selected_model", "unknown"))
        if "test_f1" in info:
            st.write(f"Test F1 {info['test_f1']:.2f} · recall {info['test_recall']:.2f} · "
                     f"precision {info['test_precision']:.2f}")
        st.caption(f"Alert threshold: probability ≥ {info['threshold']:.2f}")
    except Exception as exc:  # backend down or model missing
        st.error(f"Backend not reachable: {exc}")
        st.stop()

with st.form("sensor_form"):
    st.subheader("Sensor readings")
    cols = st.columns(3)
    readings: dict[str, float] = {}
    for i, (name, (default, low, high, step, unit)) in enumerate(SENSORS.items()):
        with cols[i % 3]:
            readings[name] = st.number_input(f"{name} ({unit})", min_value=low, max_value=high, value=default,
                                             step=step, key=name)
    submitted = st.form_submit_button("Check engine")

if submitted:
    try:
        result = backend_predict(readings)
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
        st.stop()
    probability = result["probability_maintenance"]
    message = f"{result['prediction']} - {result['label']} (probability of maintenance {probability:.0%})"
    if result["prediction"] == 1:
        st.error(message)
    else:
        st.success(message)
    st.progress(min(max(probability, 0.0), 1.0), text=f"Probability of maintenance: {probability:.2f} "
                f"(alert at ≥ {result['threshold']:.2f})")
    st.dataframe(pd.DataFrame([readings]), hide_index=True, width="stretch")

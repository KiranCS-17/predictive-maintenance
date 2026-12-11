"""
Streamlit deployment for engine maintenance classification.

Loads models/best_model.joblib and scores user-entered sensor values.
Streamlit Community Cloud: main file = app/streamlit_app.py
"""
from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "best_model.joblib"

FEATURE_COLUMNS = [
    "Engine rpm",
    "Lub oil pressure",
    "Fuel pressure",
    "Coolant pressure",
    "lub oil temp",
    "Coolant temp",
]

st.set_page_config(page_title="Engine Predictive Maintenance", layout="wide")
st.title("Predictive Maintenance — Engine Health Classifier")
st.markdown(
    "Enter live sensor readings. **1** predicts maintenance / fault risk; **0** predicts normal operation."
)

if not MODEL_PATH.exists():
    st.error(
        "Trained model not found. Run the training pipeline or CI job first "
        f"(`{MODEL_PATH}`)."
    )
    st.stop()

model = joblib.load(MODEL_PATH)

with st.form("sensor_form"):
    st.subheader("Sensor inputs")
    cols = st.columns(3)
    values: dict[str, float] = {}
    defaults = {
        "Engine rpm": 746.0,
        "Lub oil pressure": 3.16,
        "Fuel pressure": 6.5,
        "Coolant pressure": 2.3,
        "lub oil temp": 77.0,
        "Coolant temp": 78.0,
    }
    for i, feat in enumerate(FEATURE_COLUMNS):
        with cols[i % 3]:
            values[feat] = st.number_input(feat, value=float(defaults[feat]))
    submitted = st.form_submit_button("Predict maintenance need")

if submitted:
    row = pd.DataFrame([values])
    pred = int(model.predict(row)[0])
    proba = None
    if hasattr(model, "predict_proba"):
        proba = float(model.predict_proba(row)[0][1])

    label = "Maintenance recommended" if pred == 1 else "Operating normally"
    st.success(f"Prediction: **{label}** (class {pred})")
    if proba is not None:
        st.info(f"Estimated P(maintenance=1): {proba:.2%}")
    st.dataframe(row, use_container_width=True)

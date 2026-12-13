"""
Backend REST API (FastAPI).

Run from the repository root:  uvicorn backend.api:app --host 0.0.0.0 --port 8000
Interactive documentation:     http://localhost:8000/docs

Endpoints
  GET  /health      service and model status
  GET  /model-info  deployed model, parameters and test scores
  POST /predict     six sensor readings in, decision and probability out
"""
from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from backend import predictor

app = FastAPI(title="Engine Predictive Maintenance API", version="1.0.0")


class SensorReadings(BaseModel):
    """One engine snapshot. JSON keys are the dataset column names; bounds reject impossible values."""

    model_config = ConfigDict(populate_by_name=True)

    engine_rpm: float = Field(alias="Engine rpm", ge=0, le=4000, description="revolutions per minute")
    lub_oil_pressure: float = Field(alias="Lub oil pressure", ge=0, le=30)
    fuel_pressure: float = Field(alias="Fuel pressure", ge=0, le=50)
    coolant_pressure: float = Field(alias="Coolant pressure", ge=0, le=30)
    lub_oil_temp: float = Field(alias="lub oil temp", ge=0, le=250, description="°C")
    coolant_temp: float = Field(alias="Coolant temp", ge=0, le=250, description="°C")


class Prediction(BaseModel):
    prediction: int = Field(description="1 = maintenance recommended, 0 = operating normally")
    label: str
    probability_maintenance: float
    threshold: float


@app.get("/health")
def health() -> dict:
    try:
        predictor.load_model()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"status": "ok", "model_loaded": True}


@app.get("/model-info")
def model_info() -> dict:
    return predictor.model_info()


@app.post("/predict", response_model=Prediction)
def predict(readings: SensorReadings) -> dict:
    return predictor.predict(readings.model_dump(by_alias=True))

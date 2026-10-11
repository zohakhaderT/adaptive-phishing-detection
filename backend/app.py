"""FastAPI backend. Run from the repo root:
    uvicorn backend.app:app --reload --port 8000
Docs: http://localhost:8000/docs
"""
from typing import List

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from . import services
from .schemas import (BatchRequest, DriftEvent, DriftStatus, FeatureDistribution,
                      PredictRequest, SystemStatus, URLScanResult)

app = FastAPI(title="Adaptive Phishing URL Detection API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/")
def root() -> dict:
    return {"service": "adaptive-phishing-api", "docs": "/docs"}


@app.post("/predict", response_model=URLScanResult)
def predict(req: PredictRequest):
    """Classify one URL. The URL is only analysed as text, never fetched."""
    return services.analyze_url(req.url)


@app.post("/predict-batch", response_model=List[URLScanResult])
def predict_batch(req: BatchRequest):
    """Classify up to 100 URLs."""
    return services.analyze_batch(req.urls)


@app.get("/status", response_model=SystemStatus)
def status():
    """Model version, drift state and headline metrics."""
    return services.system_status()


@app.get("/model-status", response_model=SystemStatus)
def model_status():
    """Alias of /status (name used in the project plan)."""
    return services.system_status()


@app.get("/drift/status", response_model=DriftStatus)
def drift_status():
    """Latest drift state from the pipeline's drift_events.csv."""
    return services.drift_status()


@app.get("/drift-status", response_model=DriftStatus)
def drift_status_alias():
    """Alias of /drift/status (name used in the project plan)."""
    return services.drift_status()


@app.get("/drift/history", response_model=List[DriftEvent])
def drift_history():
    """Drift and adaptation events, one per window."""
    return services.drift_history()


@app.get("/drift/distributions", response_model=List[FeatureDistribution])
def drift_distributions():
    """Reference vs current feature distributions."""
    return services.distributions()

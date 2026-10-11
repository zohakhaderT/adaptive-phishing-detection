"""Pydantic models mirroring frontend/lib/types.ts. Keep both in sync."""
from typing import List, Literal
from urllib.parse import urlparse

from pydantic import BaseModel, field_validator

DriftState = Literal["STABLE", "WARNING", "DRIFT DETECTED"]
Risk = Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
MAX_URL_LEN = 2048
MAX_BATCH = 100


def _check_url(v: str) -> str:
    v = v.strip()
    if not v or len(v) > MAX_URL_LEN:
        raise ValueError(f"URL must be 1-{MAX_URL_LEN} characters")
    p = urlparse(v)
    if p.scheme not in ("http", "https") or not p.netloc:
        raise ValueError("URL must start with http:// or https:// and include a host")
    return v


class PredictRequest(BaseModel):
    url: str

    @field_validator("url")
    @classmethod
    def valid_url(cls, v: str) -> str:
        return _check_url(v)


class BatchRequest(BaseModel):
    urls: List[str]

    @field_validator("urls")
    @classmethod
    def valid_urls(cls, v: List[str]) -> List[str]:
        if not v or len(v) > MAX_BATCH:
            raise ValueError(f"Provide 1-{MAX_BATCH} URLs")
        return [_check_url(u) for u in v]


class SystemStatus(BaseModel):
    modelStatus: Literal["ACTIVE", "ADAPTING", "OFFLINE"]
    driftStatus: DriftState
    accuracy: float
    phishingRecall: float
    macroF1: float
    urlsAnalyzed: int
    lastAdaptation: str
    modelVersion: str
    backendConnected: bool


class FeatureIndicator(BaseModel):
    name: str
    value: str
    level: Literal["safe", "warning", "high"]
    importance: float


class URLScanResult(BaseModel):
    id: str
    url: str
    prediction: Literal["PHISHING", "LEGITIMATE"]
    confidence: float
    risk: Risk
    modelVersion: str
    timestamp: str
    features: List[FeatureIndicator]
    explanationSource: Literal["mock", "shap", "feature_importance"]


class DriftEvent(BaseModel):
    period: str
    kind: Literal["Stable", "Warning", "Drift Detected", "Adaptation"]
    f1: float
    note: str


class DriftStatus(BaseModel):
    state: DriftState
    score: float
    method: str
    detectedAt: str
    affectedFeatures: List[str]
    currentWindow: str
    referenceWindow: str


class DistributionPoint(BaseModel):
    bin: str
    reference: float
    current: float


class FeatureDistribution(BaseModel):
    feature: str
    points: List[DistributionPoint]

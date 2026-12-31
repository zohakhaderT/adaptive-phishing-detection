"""Pydantic models mirroring frontend/lib/types.ts. Keep both in sync."""
from typing import List, Literal, Optional
from urllib.parse import urlparse

from pydantic import BaseModel, field_validator

DriftState = Literal["STABLE", "WARNING", "DRIFT DETECTED"]
Risk = Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
DataSource = Literal["none", "sample", "pipeline_logs"]
MAX_URL_LEN = 2048
MAX_BATCH = 100


def _check_url(v: str) -> str:
    v = v.strip()
    if not v or len(v) > MAX_URL_LEN:
        raise ValueError(f"URL must be 1-{MAX_URL_LEN} characters")
    p = urlparse(v)
    if p.scheme not in ("http", "https") or not p.netloc:
        raise ValueError("URL must start with http:// or https:// and include a host")
    try:
        p.port  # raises ValueError for an impossible port
    except ValueError:
        raise ValueError("URL has an invalid port") from None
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
    modelStatus: Literal["ACTIVE", "UNAVAILABLE"]
    modelLoaded: bool
    driftStatus: DriftState
    accuracy: float
    phishingRecall: float
    macroF1: float
    urlsAnalyzed: int
    lastAdaptation: str
    modelVersion: str
    servedVersion: str
    lastPipelineVersion: Optional[str] = None
    versionMismatch: bool = False
    backendConnected: bool
    dataSource: DataSource


class FeatureIndicator(BaseModel):
    name: str
    value: str
    level: Literal["safe", "warning", "high"]
    importance: Optional[float] = None


class URLScanResult(BaseModel):
    id: str
    url: str
    prediction: Literal["PHISHING", "LEGITIMATE"]
    confidence: float
    phishingProbability: float
    risk: Risk
    modelVersion: str
    modelLoaded: bool
    timestamp: str
    features: List[FeatureIndicator]
    explanationSource: Literal["global_feature_importance", "none"]
    formatWarning: bool = False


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
    dataSource: DataSource


class DistributionPoint(BaseModel):
    bin: str
    reference: float
    current: float


class FeatureDistribution(BaseModel):
    feature: str
    points: List[DistributionPoint]


class HealthStatus(BaseModel):
    status: Literal["ok"]
    modelLoaded: bool


class ModelInfo(BaseModel):
    loaded: bool
    version: Optional[str] = None
    format: Optional[str] = None
    source: Optional[Literal["base", "active.json"]] = None
    loadedAt: Optional[str] = None
    featureCount: int
    error: Optional[str] = None

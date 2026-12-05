"""FastAPI backend. Run from the repo root:
    uvicorn backend.app:app --reload --port 8000
Docs: http://localhost:8000/docs
"""
import hmac
import logging
import os
import time
from collections import defaultdict, deque
from typing import List, Optional

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse

from . import services
from .model_registry import ModelNotLoadedError, registry
from .schemas import (
    BatchRequest,
    DriftEvent,
    DriftStatus,
    FeatureDistribution,
    HealthStatus,
    ModelInfo,
    PredictRequest,
    SystemStatus,
    URLScanResult,
)

logger = logging.getLogger(__name__)

app = FastAPI(title="Adaptive Phishing URL Detection API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# D15: host check, body size limit, simple rate limit, short validation errors
MAX_BODY_BYTES = 300_000
RATE_LIMIT_PER_MINUTE = int(os.environ.get("BACKEND_RATE_LIMIT", "600"))
_hits: dict = defaultdict(deque)

app.add_middleware(
    TrustedHostMiddleware,
    allowed_hosts=os.environ.get(
        "BACKEND_ALLOWED_HOSTS", "localhost,127.0.0.1,testserver").split(","),
)


@app.middleware("http")
async def limit_requests(request: Request, call_next):
    if request.method == "POST" and request.url.path != "/model/reload":
        length = request.headers.get("content-length")
        if length is None or not length.isdigit():
            return JSONResponse(status_code=411, content={"detail": "Content-Length required"})
        if int(length) > MAX_BODY_BYTES:
            return JSONResponse(status_code=413, content={"detail": "Request too large"})
        now = time.monotonic()
        hits = _hits[request.client.host if request.client else "unknown"]
        while hits and now - hits[0] > 60:
            hits.popleft()
        if len(hits) >= RATE_LIMIT_PER_MINUTE:
            return JSONResponse(status_code=429, content={"detail": "Too many requests"})
        hits.append(now)
    return await call_next(request)


@app.exception_handler(RequestValidationError)
async def validation_handler(_request: Request, exc: RequestValidationError):
    # Do not echo the submitted input back to the caller.
    detail = [{"loc": list(e.get("loc", [])), "msg": e.get("msg", "Invalid input")}
              for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": detail})


@app.exception_handler(ModelNotLoadedError)
async def model_not_loaded_handler(_request: Request, _exc: ModelNotLoadedError):
    return JSONResponse(status_code=503, content={"detail": "Model not available"})


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, _exc: Exception):
    logger.exception("Unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse(status_code=500, content={"detail": "Internal error"})


@app.get("/")
def root() -> dict:
    return {"service": "adaptive-phishing-api", "docs": "/docs"}


@app.get("/health", response_model=HealthStatus)
def health():
    """Liveness probe; always returns 200 with current modelLoaded state."""
    return {"status": "ok", "modelLoaded": bool(registry.info()["loaded"])}


@app.get("/model/info", response_model=ModelInfo)
def model_info():
    """Return metadata about the currently loaded model."""
    return registry.info()


@app.post("/model/reload", response_model=ModelInfo)
def model_reload(x_admin_token: Optional[str] = Header(default=None, alias="X-Admin-Token")):
    """Reload the active model from disk (protected by BACKEND_ADMIN_TOKEN)."""
    expected = os.environ.get("BACKEND_ADMIN_TOKEN", "")
    if not expected:
        raise HTTPException(status_code=503, detail="reload disabled")
    if x_admin_token is None or not hmac.compare_digest(x_admin_token, expected):
        raise HTTPException(status_code=401, detail="Unauthorized")
    return registry.reload()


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

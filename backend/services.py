"""Business logic. Returns plain dicts (camelCase) that match schemas.py.

Prediction: uses ModelRegistry (base model or adapted model via models/active.json)
and Member 1's features.feature_extractor.extract_features(url). Never falls back
to stubs.
Drift / model status: reads pipeline logs from evaluation/results/*. Sample files in
backend/data/ are disabled by default and only used when BACKEND_ALLOW_SAMPLE_DATA=1.
"""
from __future__ import annotations

import csv
import json
import logging
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

import pandas as pd

from .model_registry import ModelNotLoadedError, get_feature_extractor, registry

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "evaluation" / "results"
SAMPLE_DIR = Path(__file__).resolve().parent / "data"

_lock = threading.Lock()
_urls_analyzed = 0

# Display-only UI thresholds for the 16 lexical features.
# These levels are visual hints only and do not represent or influence model logic.
_UPPER_THRESHOLDS = {
    "url_length": (54, 75),
    "hostname_length": (30, 50),
    "path_length": (30, 60),
    "query_length": (20, 60),
    "num_digits": (5, 10),
    "num_dots": (3, 5),
    "num_hyphens": (2, 4),
    "num_underscores": (2, 4),
    "num_percent_symbols": (1, 3),
    "num_slashes": (5, 8),
    "num_query_parameters": (2, 4),
    "num_subdomains": (1, 2),
}
_BINARY_HIGH_FEATURES = {"has_ip_address", "has_suspicious_keyword", "num_at_symbols"}


# ---------- file & env helpers ----------
def _allow_sample_data() -> bool:
    return os.environ.get("BACKEND_ALLOW_SAMPLE_DATA", "").strip().lower() in ("1", "true", "yes")


def _resolve_source(filenames: tuple[str, ...]) -> tuple[Optional[Path], str]:
    if any((RESULTS_DIR / name).exists() for name in filenames):
        return RESULTS_DIR, "pipeline_logs"
    if _allow_sample_data() and any((SAMPLE_DIR / name).exists() for name in filenames):
        return SAMPLE_DIR, "sample"
    return None, "none"


def _read_csv_from(base_dir: Optional[Path], name: str) -> list:
    if base_dir is None:
        return []
    path = base_dir / name
    if not path.exists():
        return []
    try:
        with path.open(newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    except OSError:
        return []


def _read_json_from(base_dir: Optional[Path], name: str, default):
    if base_dir is None:
        return default
    path = base_dir / name
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _truthy(v) -> bool:
    return str(v).strip().lower() in ("true", "1", "yes")


def _num(v, default=0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


# ---------- prediction & feature formatting ----------
def _sanitize_url_for_log(url: str) -> str:
    """Strip query/fragment and truncate to 80 chars so secrets in URLs are never logged."""
    p = urlparse(url)
    host = p.netloc.rsplit("@", 1)[-1]  # never log user:password
    clean = f"{p.scheme}://{host}{p.path}" if p.scheme and p.netloc else url.split("?", 1)[0]
    return clean[:80] + ("..." if len(clean) > 80 else "")


_DRIFT_WARNING_MIN = 0.1875


def _drift_alert_threshold() -> float:
    try:
        from drift.config import load_drift_config

        return float(load_drift_config().drift_score_threshold)
    except Exception:
        return 0.25


def _is_warning_score(score: float, drift_threshold: float) -> bool:
    return _DRIFT_WARNING_MIN <= score < drift_threshold


def _has_unvalidated_format(url: str) -> bool:
    """Return True for URL shapes where the model is less reliable or unmeasured:
    a non-root path, query, fragment, username or port. Scheme, ``www.`` and a
    root trailing slash do not matter."""
    s = url.strip()
    if "?" in s or "#" in s:
        return True
    try:
        p = urlparse(s if "://" in s else f"//{s}")
        port = p.port
    except ValueError:
        return True
    return "@" in p.netloc or port is not None or p.path not in ("", "/") or bool(p.params)


def _risk(p_phish: float) -> str:
    if p_phish < 0.3:
        return "LOW"
    if p_phish < 0.6:
        return "MEDIUM"
    if p_phish < 0.85:
        return "HIGH"
    return "CRITICAL"


def _feature_level(name: str, raw_val: float) -> str:
    if name == "uses_https":
        return "safe" if raw_val >= 1 else "warning"
    if name in _BINARY_HIGH_FEATURES:
        return "high" if raw_val > 0 else "safe"
    warn_gt, high_gt = _UPPER_THRESHOLDS.get(name, (float("inf"), float("inf")))
    if raw_val > high_gt:
        return "high"
    if raw_val > warn_gt:
        return "warning"
    return "safe"


def _build_feature_indicators(
    feature_columns: tuple[str, ...],
    feats: dict,
    importances: Optional[tuple[float, ...]],
) -> list[dict]:
    indicators = []
    for idx, col in enumerate(feature_columns):
        val = feats[col]
        imp = importances[idx] if importances is not None else None
        indicators.append(
            {
                "name": col,
                "value": str(val),
                "level": _feature_level(col, _num(val)),
                "importance": imp,
            }
        )
    return indicators


def _analyze_urls(urls: list[str]) -> list[dict]:
    global _urls_analyzed
    feature_columns, extract_fn = get_feature_extractor()
    if feature_columns is None or extract_fn is None:
        raise ModelNotLoadedError("Model not available")

    extracted = [extract_fn(u) for u in urls]
    feature_df = pd.DataFrame(
        [[row[col] for col in feature_columns] for row in extracted],
        columns=feature_columns,
    )
    probs, snap = registry.predict_with_snapshot(feature_df)

    now_iso = datetime.now(timezone.utc).isoformat()
    explanation_source = (
        "global_feature_importance" if snap.feature_importances is not None else "none"
    )

    results = []
    for url, feats, raw_prob in zip(urls, extracted, probs):
        logger.info("Predicting URL: %s", _sanitize_url_for_log(url))
        p_phish = min(max(float(raw_prob), 0.0), 1.0)
        is_phishing = p_phish >= 0.5
        confidence = p_phish if is_phishing else (1.0 - p_phish)
        results.append(
            {
                "id": uuid.uuid4().hex[:12],
                "url": url,
                "prediction": "PHISHING" if is_phishing else "LEGITIMATE",
                "confidence": round(confidence, 4),
                "phishingProbability": round(p_phish, 4),
                "risk": _risk(p_phish),
                "modelVersion": snap.version or "base",
                "modelLoaded": True,
                "timestamp": now_iso,
                "features": _build_feature_indicators(
                    snap.feature_columns, feats, snap.feature_importances
                ),
                "explanationSource": explanation_source,
                "formatWarning": _has_unvalidated_format(url),
            }
        )

    with _lock:
        _urls_analyzed += len(results)
    return results


def analyze_url(url: str) -> dict:
    return _analyze_urls([url])[0]


def analyze_batch(urls: list[str]) -> list[dict]:
    return _analyze_urls(urls)


# ---------- log-based status ----------
def _drift_status_from_dir(base_dir: Optional[Path], data_source: str) -> dict:
    rows = _read_csv_from(base_dir, "drift_events.csv")
    if not rows:
        return {
            "state": "STABLE",
            "score": 0.0,
            "method": "No pipeline run yet",
            "detectedAt": "-",
            "affectedFeatures": [],
            "currentWindow": "-",
            "referenceWindow": "-",
            "dataSource": data_source,
        }
    last = rows[-1]
    score = _num(last.get("score"))
    drift_threshold = _drift_alert_threshold()
    state = (
        "DRIFT DETECTED"
        if _truthy(last.get("drift"))
        else "WARNING"
        if _is_warning_score(score, drift_threshold)
        else "STABLE"
    )
    detected = next(
        (r.get("timestamp", "-") for r in reversed(rows) if _truthy(r.get("drift"))), "-"
    )
    feats = [f.strip() for f in (last.get("affected_features") or "").split("|") if f.strip()]
    # The pipeline moves the detector's reference to the window of each model update.
    reference_window = rows[0].get("window_id", "1")
    for a in _read_csv_from(base_dir, "adaptation_events.csv"):
        if _truthy(a.get("updated")) and _num(a.get("window_id")) < _num(last.get("window_id")):
            reference_window = a.get("window_id")
    return {
        "state": state,
        "score": round(score, 4),
        "method": "Window-based drift detector (from pipeline logs)",
        "detectedAt": detected,
        "affectedFeatures": feats,
        "currentWindow": f"Window {last.get('window_id', '?')}",
        "referenceWindow": f"Window {reference_window}",
        "dataSource": data_source,
    }


def drift_status() -> dict:
    base_dir, data_source = _resolve_source(("drift_events.csv",))
    return _drift_status_from_dir(base_dir, data_source)


def drift_history() -> list:
    base_dir, _ = _resolve_source(("drift_events.csv", "adaptation_events.csv"))
    if base_dir is None:
        return []
    events = []
    adapt = {
        r.get("window_id"): r for r in _read_csv_from(base_dir, "adaptation_events.csv")
    }
    drift_threshold = _drift_alert_threshold()
    for r in _read_csv_from(base_dir, "drift_events.csv"):
        wid, score = r.get("window_id", "?"), _num(r.get("score"))
        drift = _truthy(r.get("drift"))
        kind = (
            "Drift Detected"
            if drift
            else "Warning"
            if _is_warning_score(score, drift_threshold)
            else "Stable"
        )
        events.append(
            {
                "period": f"Window {wid}",
                "kind": kind,
                "f1": _num(r.get("f1")),
                "note": f"Drift score {score:.2f}",
            }
        )
        if wid in adapt:
            a = adapt[wid]
            events.append(
                {
                    "period": f"Window {wid}",
                    "kind": "Adaptation",
                    "f1": _num(r.get("f1")),
                    "note": (
                        f"Model updated to {a.get('model_version', '?')} "
                        f"using {a.get('samples_used', '?')} samples"
                    ) if _truthy(a.get("updated")) else (
                        f"No update: {a.get('reason') or a.get('status') or 'skipped'}"
                    ),
                }
            )
    return events


def distributions() -> list:
    base_dir, _ = _resolve_source(("distributions.json",))
    if base_dir is None:
        return []
    data = _read_json_from(base_dir, "distributions.json", [])
    return data if isinstance(data, list) else []


def system_status() -> dict:
    model_info = registry.info()
    model_loaded = bool(model_info["loaded"])
    base_dir, data_source = _resolve_source(
        ("metrics.json", "adaptation_events.csv", "drift_events.csv")
    )
    metrics = _read_json_from(base_dir, "metrics.json", {})
    updated = [
        r for r in _read_csv_from(base_dir, "adaptation_events.csv") if _truthy(r.get("updated"))
    ]
    last = (
        f"Window {updated[-1].get('window_id')} ({updated[-1].get('model_version')})"
        if updated
        else "Never"
    )
    served_version = model_info["version"] or "unavailable"
    last_pipeline_version = (
        (updated[-1].get("model_version") or "").strip() or None if updated else None
    )
    version_mismatch = (
        last_pipeline_version is not None and served_version != last_pipeline_version
    )
    drift_info = _drift_status_from_dir(base_dir, data_source)
    return {
        "modelStatus": "ACTIVE" if model_loaded else "UNAVAILABLE",
        "modelLoaded": model_loaded,
        "driftStatus": drift_info["state"],
        "accuracy": _num(metrics.get("accuracy")) if isinstance(metrics, dict) else 0.0,
        "phishingRecall": _num(metrics.get("phishingRecall")) if isinstance(metrics, dict) else 0.0,
        "macroF1": _num(metrics.get("macroF1")) if isinstance(metrics, dict) else 0.0,
        "urlsAnalyzed": _urls_analyzed,
        "lastAdaptation": last,
        "modelVersion": served_version,
        "servedVersion": served_version,
        "lastPipelineVersion": last_pipeline_version,
        "versionMismatch": version_mismatch,
        "backendConnected": True,
        "dataSource": data_source,
    }

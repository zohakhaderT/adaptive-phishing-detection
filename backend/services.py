"""Business logic. Returns plain dicts (camelCase) that match schemas.py.

Prediction: uses Member 1's models.predict.predict_url when it works,
otherwise falls back to stubs.predict_url.
Drift / model status: read from CSV logs written by the pipeline (Member 5):
    evaluation/results/drift_events.csv       window_id,drift,score,timestamp[,f1,affected_features]
    evaluation/results/adaptation_events.csv  window_id,updated,samples_used,model_version
    evaluation/results/model_versions.csv     model_version,... (last row = current)
    evaluation/results/metrics.json           {"accuracy":..,"phishingRecall":..,"macroF1":..}
    evaluation/results/distributions.json     [{"feature":..,"points":[{"bin","reference","current"}]}]
If a file is missing, the sample copy in backend/data/ is used instead.
"""
import csv
import ipaddress
import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

from . import stubs

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "evaluation" / "results"
SAMPLE_DIR = Path(__file__).resolve().parent / "data"

try:  # Member 1's real predictor (optional until merged)
    from models.predict import predict_url as _real_predict
except Exception:  # ImportError or anything raised while importing
    _real_predict = None

_lock = threading.Lock()
_urls_analyzed = 0


# ---------- file helpers ----------
def _locate(name: str) -> Path:
    real = RESULTS_DIR / name
    return real if real.exists() else SAMPLE_DIR / name


def _read_csv(name: str) -> list:
    path = _locate(name)
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _read_json(name: str, default):
    path = _locate(name)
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


# ---------- prediction ----------
def _normalise(raw) -> dict:
    """Accept dict, (label, conf) tuple or bare label from the real predictor."""
    if isinstance(raw, dict):
        label, conf = raw.get("prediction", raw.get("label")), raw.get("confidence", raw.get("score"))
    elif isinstance(raw, (tuple, list)) and len(raw) >= 2:
        label, conf = raw[0], raw[1]
    else:
        label, conf = raw, 0.5
    label = str(label).strip().lower()
    phishing = label in ("phishing", "1", "true", "malicious", "bad")
    conf = min(max(_num(conf, 0.5), 0.0), 1.0)
    return {"prediction": "PHISHING" if phishing else "LEGITIMATE", "confidence": conf}


def _predict(url: str):
    """Returns (normalised result, used_real_model)."""
    if _real_predict is not None:
        try:
            return _normalise(_real_predict(url)), True
        except Exception:
            pass  # model not trained yet etc. -> fall back to stub
    return _normalise(stubs.predict_url(url)), False


def _risk(prediction: str, confidence: float) -> str:
    p_phish = confidence if prediction == "PHISHING" else 1 - confidence
    if p_phish < 0.3:
        return "LOW"
    if p_phish < 0.6:
        return "MEDIUM"
    if p_phish < 0.85:
        return "HIGH"
    return "CRITICAL"


def _is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def build_features(url: str) -> list:
    """Simple lexical indicators. Importance values are static heuristic weights."""
    p = urlparse(url)
    host = p.hostname or ""
    low = url.lower()
    words = [w for w in stubs.SUSPICIOUS_WORDS if w in low]
    subdomains = max(host.count(".") - 1, 0)
    digits = sum(c.isdigit() for c in url)
    return [
        {"name": "URL length", "value": str(len(url)),
         "level": "high" if len(url) > 75 else "warning" if len(url) > 54 else "safe", "importance": 0.10},
        {"name": "Subdomains", "value": str(subdomains),
         "level": "high" if subdomains >= 3 else "warning" if subdomains == 2 else "safe", "importance": 0.12},
        {"name": "IP address as host", "value": "yes" if _is_ip(host) else "no",
         "level": "high" if _is_ip(host) else "safe", "importance": 0.15},
        {"name": "Suspicious keywords", "value": ", ".join(words) if words else "none",
         "level": "high" if len(words) >= 2 else "warning" if words else "safe", "importance": 0.13},
        {"name": "Digits in URL", "value": str(digits),
         "level": "high" if digits > 10 else "warning" if digits > 5 else "safe", "importance": 0.06},
        {"name": "HTTPS", "value": "yes" if p.scheme == "https" else "no",
         "level": "safe" if p.scheme == "https" else "warning", "importance": 0.05},
        {"name": "'@' in URL", "value": "yes" if "@" in url else "no",
         "level": "high" if "@" in url else "safe", "importance": 0.08},
    ]


def analyze_url(url: str) -> dict:
    global _urls_analyzed
    result, used_real = _predict(url)
    with _lock:
        _urls_analyzed += 1
    return {
        "id": uuid.uuid4().hex[:12],
        "url": url,
        "prediction": result["prediction"],
        "confidence": round(result["confidence"], 4),
        "risk": _risk(result["prediction"], result["confidence"]),
        "modelVersion": current_model_version(),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "features": build_features(url),
        "explanationSource": "feature_importance" if used_real else "mock",
    }


def analyze_batch(urls: list) -> list:
    return [analyze_url(u) for u in urls]


# ---------- log-based status ----------
def current_model_version() -> str:
    rows = _read_csv("model_versions.csv")
    if rows:
        r = rows[-1]
        return r.get("model_version") or r.get("version") or "v1"
    return "v1"


def drift_history() -> list:
    events = []
    adapt = {r.get("window_id"): r for r in _read_csv("adaptation_events.csv") if _truthy(r.get("updated"))}
    for r in _read_csv("drift_events.csv"):
        wid, score = r.get("window_id", "?"), _num(r.get("score"))
        drift = _truthy(r.get("drift"))
        kind = "Drift Detected" if drift else "Warning" if score >= 0.4 else "Stable"
        events.append({"period": f"Window {wid}", "kind": kind, "f1": _num(r.get("f1")),
                       "note": f"Drift score {score:.2f}"})
        if wid in adapt:
            a = adapt[wid]
            events.append({"period": f"Window {wid}", "kind": "Adaptation", "f1": _num(r.get("f1")),
                           "note": f"Model updated to {a.get('model_version', '?')} using {a.get('samples_used', '?')} samples"})
    return events


def drift_status() -> dict:
    rows = _read_csv("drift_events.csv")
    if not rows:
        return {"state": "STABLE", "score": 0.0, "method": "No drift data yet", "detectedAt": "-",
                "affectedFeatures": [], "currentWindow": "-", "referenceWindow": "-"}
    last = rows[-1]
    score = _num(last.get("score"))
    state = "DRIFT DETECTED" if _truthy(last.get("drift")) else "WARNING" if score >= 0.4 else "STABLE"
    detected = next((r.get("timestamp", "-") for r in reversed(rows) if _truthy(r.get("drift"))), "-")
    feats = [f.strip() for f in (last.get("affected_features") or "").split("|") if f.strip()]
    return {"state": state, "score": round(score, 4), "method": "Window-based drift detector (from pipeline logs)",
            "detectedAt": detected, "affectedFeatures": feats,
            "currentWindow": f"Window {last.get('window_id', '?')}",
            "referenceWindow": f"Window {rows[0].get('window_id', '1')}"}


def distributions() -> list:
    data = _read_json("distributions.json", [])
    return data if isinstance(data, list) else []


def system_status() -> dict:
    metrics = _read_json("metrics.json", {})
    updated = [r for r in _read_csv("adaptation_events.csv") if _truthy(r.get("updated"))]
    last = f"Window {updated[-1].get('window_id')} ({updated[-1].get('model_version')})" if updated else "Never"
    return {
        "modelStatus": "ACTIVE",
        "driftStatus": drift_status()["state"],
        "accuracy": _num(metrics.get("accuracy")),
        "phishingRecall": _num(metrics.get("phishingRecall")),
        "macroF1": _num(metrics.get("macroF1")),
        "urlsAnalyzed": _urls_analyzed,
        "lastAdaptation": last,
        "modelVersion": current_model_version(),
        "backendConnected": True,
    }

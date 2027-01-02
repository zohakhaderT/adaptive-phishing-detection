"""Backend tests. Run from the repo root: python -m pytest -q backend"""
from __future__ import annotations

import ipaddress
import json
import logging
import re
from pathlib import Path
from urllib.parse import urlparse

import joblib
import numpy as np
import pandas as pd
import pytest
import xgboost as xgb
from fastapi.testclient import TestClient

import features.feature_extractor as fe
from backend import model_registry, schemas, services, stubs
from backend.app import app

client = TestClient(app, raise_server_exceptions=False)
GOOD = "https://www.wikipedia.org/"
BAD = "http://192.168.1.5/secure-login/verify-account@update.php"

_M1_FEATURE_COLUMNS = [
    "url_length", "hostname_length", "path_length", "query_length",
    "num_digits", "num_dots", "num_hyphens", "num_underscores",
    "num_at_symbols", "num_percent_symbols", "num_slashes",
    "num_query_parameters", "num_subdomains", "has_ip_address",
    "uses_https", "has_suspicious_keyword",
]
_M1_SUSPICIOUS = [
    "login", "verify", "update", "secure",
    "account", "password", "signin", "bank",
]


def _fallback_extract_features(url: str) -> dict:
    """In-memory copy of M1's extractor used ONLY if features/feature_extractor.py is empty."""
    url = str(url).strip()
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", url):
        url = "http://" + url
    parsed = urlparse(url)
    hostname = parsed.hostname or ""
    path = parsed.path or ""
    query = parsed.query or ""
    try:
        ipaddress.ip_address(hostname)
        has_ip = 1
    except ValueError:
        has_ip = 0
    feats = {
        "url_length": len(url),
        "hostname_length": len(hostname),
        "path_length": len(path),
        "query_length": len(query),
        "num_digits": sum(c.isdigit() for c in url),
        "num_dots": url.count("."),
        "num_hyphens": url.count("-"),
        "num_underscores": url.count("_"),
        "num_at_symbols": url.count("@"),
        "num_percent_symbols": url.count("%"),
        "num_slashes": url.count("/"),
        "num_query_parameters": len(query.split("&")) if query else 0,
        "num_subdomains": max(0, len(hostname.split(".")) - 2),
        "has_ip_address": has_ip,
        "uses_https": int(parsed.scheme.lower() == "https"),
        "has_suspicious_keyword": int(any(w in url.lower() for w in _M1_SUSPICIOUS)),
    }
    return {col: feats[col] for col in _M1_FEATURE_COLUMNS}


@pytest.fixture(scope="session", autouse=True)
def _ensure_feature_extractor():
    """Ensure M1's feature_extractor interface exists even on unmerged M4 branch."""
    if hasattr(fe, "FEATURE_COLUMNS") and hasattr(fe, "extract_features"):
        yield
        return
    fe.FEATURE_COLUMNS = list(_M1_FEATURE_COLUMNS)
    fe.extract_features = _fallback_extract_features
    yield
    delattr(fe, "FEATURE_COLUMNS")
    delattr(fe, "extract_features")


def _train_tiny_xgb(
    columns: list[str],
    seed: int = 42,
    X_override: pd.DataFrame | None = None,
    y_override: np.ndarray | None = None,
) -> xgb.XGBClassifier:
    if X_override is not None and y_override is not None:
        X, y = X_override, y_override
    else:
        rng = np.random.default_rng(seed)
        X = pd.DataFrame(rng.integers(0, 20, size=(40, len(columns))), columns=columns)
        y = np.array([0, 1] * 20, dtype=int)
    clf = xgb.XGBClassifier(
        n_estimators=4,
        max_depth=2,
        learning_rate=0.5,
        eval_metric="logloss",
        random_state=seed,
    )
    clf.fit(X, y)
    if not hasattr(clf, "_estimator_type"):
        clf._estimator_type = "classifier"
    return clf


@pytest.fixture(autouse=True)
def _isolated_backend_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Isolate MODEL_PATH, MODELS_DIR, RESULTS_DIR, and sample flag per test."""
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    base_model_path = models_dir / "base_model.json"
    clf = _train_tiny_xgb(list(fe.FEATURE_COLUMNS))
    clf.save_model(str(base_model_path))

    monkeypatch.setattr(model_registry, "MODELS_DIR", models_dir)
    monkeypatch.setattr(services, "RESULTS_DIR", tmp_path / "empty_results")
    monkeypatch.setenv("MODEL_PATH", str(base_model_path))
    monkeypatch.delenv("BACKEND_ALLOW_SAMPLE_DATA", raising=False)
    monkeypatch.delenv("BACKEND_ADMIN_TOKEN", raising=False)
    model_registry.registry.load()
    yield {
        "models_dir": models_dir,
        "base_model_path": base_model_path,
        "tmp_path": tmp_path,
    }


# ---------- 10 existing tests (preserved; test_predict_flags_suspicious tests stub directly) ----------

def test_root():
    assert client.get("/").status_code == 200


def test_predict_shape():
    r = client.post("/predict", json={"url": GOOD})
    assert r.status_code == 200
    d = r.json()
    for k in ("id", "url", "prediction", "confidence", "risk", "modelVersion",
              "timestamp", "features", "explanationSource"):
        assert k in d
    assert d["prediction"] in ("PHISHING", "LEGITIMATE")
    assert 0 <= d["confidence"] <= 1
    assert d["features"] and "importance" in d["features"][0]


def test_predict_flags_suspicious():
    # Originally asserted the rule-based stub's heuristic; now tests stubs.py directly.
    assert stubs.predict_url(BAD)["prediction"] == "PHISHING"


def test_predict_rejects_bad_input():
    for bad in ("", "not a url", "ftp://example.com", "javascript:alert(1)"):
        assert client.post("/predict", json={"url": bad}).status_code == 422
    assert client.post("/predict", json={}).status_code == 422


def test_predict_batch():
    r = client.post("/predict-batch", json={"urls": [GOOD, BAD]})
    assert r.status_code == 200 and len(r.json()) == 2
    assert client.post("/predict-batch", json={"urls": []}).status_code == 422
    assert client.post("/predict-batch", json={"urls": [GOOD] * 101}).status_code == 422


def test_status_and_alias():
    d = client.get("/status").json()
    for k in ("modelStatus", "driftStatus", "accuracy", "phishingRecall", "macroF1",
              "urlsAnalyzed", "lastAdaptation", "modelVersion", "servedVersion",
              "lastPipelineVersion", "versionMismatch", "backendConnected"):
        assert k in d
    assert client.get("/model-status").json().keys() == d.keys()


def test_drift_status_and_alias():
    d = client.get("/drift/status").json()
    for k in ("state", "score", "method", "detectedAt", "affectedFeatures",
              "currentWindow", "referenceWindow"):
        assert k in d
    assert client.get("/drift-status").status_code == 200


def test_drift_history(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("BACKEND_ALLOW_SAMPLE_DATA", "1")
    d = client.get("/drift/history").json()
    assert d and {"period", "kind", "f1", "note"} <= d[0].keys()
    assert any(e["kind"] == "Adaptation" for e in d)


def test_distributions(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("BACKEND_ALLOW_SAMPLE_DATA", "1")
    d = client.get("/drift/distributions").json()
    assert d and {"bin", "reference", "current"} <= d[0]["points"][0].keys()


def test_cors_header():
    r = client.options("/predict", headers={"Origin": "http://localhost:3000",
                                            "Access-Control-Request-Method": "POST"})
    assert r.headers.get("access-control-allow-origin") == "http://localhost:3000"


# ---------- T6: New hermetic tests ----------

def test_predict_uses_real_model_and_reports_version():
    r = client.post("/predict", json={"url": GOOD})
    assert r.status_code == 200
    d = r.json()
    assert d["modelVersion"] == "base"
    assert d["modelLoaded"] is True
    assert d["explanationSource"] == "global_feature_importance"
    assert 0.0 <= d["phishingProbability"] <= 1.0
    expected_pred = "PHISHING" if d["phishingProbability"] >= 0.5 else "LEGITIMATE"
    assert d["prediction"] == expected_pred
    expected_conf = d["phishingProbability"] if expected_pred == "PHISHING" else 1.0 - d["phishingProbability"]
    assert abs(d["confidence"] - expected_conf) <= 1e-3


def test_predict_returns_503_when_model_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    missing = tmp_path / "missing_secret_dir" / "nope.json"
    monkeypatch.setenv("MODEL_PATH", str(missing))
    info = model_registry.registry.load()
    assert info["loaded"] is False

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json() == {"status": "ok", "modelLoaded": False}

    for endpoint, payload in (("/predict", {"url": GOOD}), ("/predict-batch", {"urls": [GOOD]})):
        resp = client.post(endpoint, json=payload)
        assert resp.status_code == 503
        assert resp.json() == {"detail": "Model not available"}
        assert "missing_secret_dir" not in resp.text
        assert "nope.json" not in resp.text
        assert "Traceback" not in resp.text


def test_predict_never_uses_stub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    def _boom(_url: str):
        raise AssertionError("stubs.predict_url must never be called")

    monkeypatch.setattr(stubs, "predict_url", _boom)
    assert client.post("/predict", json={"url": GOOD}).status_code == 200

    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "does_not_exist.json"))
    model_registry.registry.load()
    resp = client.post("/predict", json={"url": GOOD})
    assert resp.status_code == 503


def test_model_with_wrong_feature_columns_is_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    wrong_cols = [f"wrong_{i}" for i in range(len(fe.FEATURE_COLUMNS))]
    bad_model_path = tmp_path / "wrong_cols.json"
    _train_tiny_xgb(wrong_cols).save_model(str(bad_model_path))

    monkeypatch.setenv("MODEL_PATH", str(bad_model_path))
    info = model_registry.registry.load()
    assert info["loaded"] is False
    assert info["error"] is not None
    assert client.post("/predict", json={"url": GOOD}).status_code == 503


def test_status_without_logs_reports_no_data_and_not_active(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "absent.json"))
    model_registry.registry.load()

    status = client.get("/status").json()
    assert status["dataSource"] == "none"
    assert status["modelLoaded"] is False
    assert status["modelStatus"] == "UNAVAILABLE"
    assert status["accuracy"] == 0.0
    assert status["phishingRecall"] == 0.0
    assert status["macroF1"] == 0.0
    assert status["lastAdaptation"] == "Never"
    assert status["servedVersion"] == "unavailable"
    assert status["lastPipelineVersion"] is None
    assert status["versionMismatch"] is False
    assert status["driftStatus"] == "STABLE"

    drift = client.get("/drift/status").json()
    assert drift["dataSource"] == "none"
    assert drift["state"] == "STABLE"
    assert drift["method"] == "No pipeline run yet"

    assert client.get("/drift/history").json() == []
    assert client.get("/drift/distributions").json() == []


def test_status_with_sample_flag_labels_data_source_sample(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("BACKEND_ALLOW_SAMPLE_DATA", "1")
    status = client.get("/status").json()
    assert status["dataSource"] == "sample"
    assert status["accuracy"] > 0

    drift = client.get("/drift/status").json()
    assert drift["dataSource"] == "sample"


def test_status_with_real_logs_reports_pipeline_logs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    results_dir = tmp_path / "eval_results"
    results_dir.mkdir()
    (results_dir / "metrics.json").write_text(
        json.dumps({"accuracy": 0.91, "phishingRecall": 0.89, "macroF1": 0.90}),
        encoding="utf-8",
    )
    (results_dir / "drift_events.csv").write_text(
        "window_id,drift,score,timestamp,f1,affected_features\n"
        "1,false,0.12,2026-12-01T10:00:00Z,0.95,\n"
        "2,true,0.85,2026-12-01T10:05:00Z,0.84,url_length|path_length\n",
        encoding="utf-8",
    )
    (results_dir / "adaptation_events.csv").write_text(
        "window_id,updated,samples_used,model_version\n"
        "2,true,50,v2\n",
        encoding="utf-8",
    )
    (results_dir / "model_versions.csv").write_text(
        "model_version,trained_at,f1\nv99,2026-12-01T10:05:00Z,0.90\n",
        encoding="utf-8",
    )
    (results_dir / "distributions.json").write_text(
        json.dumps([{"feature": "url_length", "points": [{"bin": "0-50", "reference": 80.0, "current": 40.0}]}]),
        encoding="utf-8",
    )

    monkeypatch.setattr(services, "RESULTS_DIR", results_dir)
    status = client.get("/status").json()
    assert status["dataSource"] == "pipeline_logs"
    assert status["accuracy"] == 0.91
    assert status["phishingRecall"] == 0.89
    assert status["macroF1"] == 0.90
    assert status["driftStatus"] == "DRIFT DETECTED"
    assert status["lastAdaptation"] == "Window 2 (v2)"
    # modelVersion/servedVersion must come from ModelRegistry, never from model_versions.csv
    assert status["modelVersion"] == "base"
    assert status["servedVersion"] == "base"
    assert status["lastPipelineVersion"] == "v2"
    assert status["versionMismatch"] is True

    drift = client.get("/drift/status").json()
    assert drift["dataSource"] == "pipeline_logs"
    assert drift["state"] == "DRIFT DETECTED"
    assert drift["affectedFeatures"] == ["url_length", "path_length"]
    assert len(client.get("/drift/history").json()) == 3
    assert len(client.get("/drift/distributions").json()) == 1


def test_model_info_and_reload_requires_token(monkeypatch: pytest.MonkeyPatch):
    info = client.get("/model/info")
    assert info.status_code == 200
    info_json = info.json()
    assert info_json["loaded"] is True
    assert info_json["version"] == "base"
    assert info_json["source"] == "base"
    assert info_json["featureCount"] == 16
    assert info_json["error"] is None

    # No BACKEND_ADMIN_TOKEN configured -> 503 reload disabled
    monkeypatch.delenv("BACKEND_ADMIN_TOKEN", raising=False)
    r_disabled = client.post("/model/reload")
    assert r_disabled.status_code == 503
    assert r_disabled.json() == {"detail": "reload disabled"}

    # Configured token -> wrong/missing token gives 401, right token gives 200
    monkeypatch.setenv("BACKEND_ADMIN_TOKEN", "top-secret-token")
    assert client.post("/model/reload").status_code == 401
    assert client.post("/model/reload", headers={"X-Admin-Token": "wrong"}).status_code == 401

    ok = client.post("/model/reload", headers={"X-Admin-Token": "top-secret-token"})
    assert ok.status_code == 200
    assert ok.json()["loaded"] is True


def test_reload_serves_new_version(_isolated_backend_env, monkeypatch: pytest.MonkeyPatch):
    models_dir: Path = _isolated_backend_env["models_dir"]
    cols = list(fe.FEATURE_COLUMNS)
    target_row = pd.DataFrame([[fe.extract_features(GOOD)[c] for c in cols]], columns=cols)
    alt_row = pd.DataFrame([[999] * len(cols)], columns=cols)
    X_pair = pd.concat([target_row, alt_row] * 10, ignore_index=True)

    # Model 1 predicts LEGITIMATE (0) on GOOD; Model 2 predicts PHISHING (1) on GOOD.
    m1 = _train_tiny_xgb(cols, X_override=X_pair, y_override=np.array([0, 1] * 10))
    m1.save_model(str(_isolated_backend_env["base_model_path"]))
    model_registry.registry.load()

    before = client.post("/predict", json={"url": GOOD}).json()
    assert before["modelVersion"] == "base"
    assert before["prediction"] == "LEGITIMATE"

    m2 = _train_tiny_xgb(cols, X_override=X_pair, y_override=np.array([1, 0] * 10))
    adapted_dir = models_dir / "adapted"
    adapted_dir.mkdir()
    m2_path = adapted_dir / "model_v2.joblib"
    joblib.dump(m2, m2_path)

    (models_dir / "active.json").write_text(
        json.dumps(
            {
                "version": "v2",
                "path": "adapted/model_v2.joblib",
                "format": "joblib",
                "updated_at": "2026-12-06T12:00:00Z",
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("BACKEND_ADMIN_TOKEN", "reload-secret")
    reloaded = client.post("/model/reload", headers={"X-Admin-Token": "reload-secret"})
    assert reloaded.status_code == 200
    assert reloaded.json()["version"] == "v2"
    assert reloaded.json()["format"] == "joblib"
    assert reloaded.json()["source"] == "active.json"

    after = client.post("/predict", json={"url": GOOD}).json()
    assert after["modelVersion"] == "v2"
    assert after["prediction"] == "PHISHING"
    assert after["prediction"] != before["prediction"]


def test_active_json_path_traversal_rejected(_isolated_backend_env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    models_dir: Path = _isolated_backend_env["models_dir"]
    outside_model = tmp_path / "outside.joblib"
    joblib.dump(_train_tiny_xgb(list(fe.FEATURE_COLUMNS)), outside_model)

    monkeypatch.setenv("BACKEND_ADMIN_TOKEN", "tok")
    for bad_path in ("../outside.joblib", str(outside_model)):
        (models_dir / "active.json").write_text(
            json.dumps({"version": "v9", "path": bad_path, "format": "joblib"}),
            encoding="utf-8",
        )
        res = client.post("/model/reload", headers={"X-Admin-Token": "tok"})
        assert res.status_code == 200
        info = res.json()
        assert info["loaded"] is True
        assert info["version"] == "base"
        assert info["error"] is not None
        assert client.post("/predict", json={"url": GOOD}).status_code == 200


def test_bad_active_json_keeps_previous_model(_isolated_backend_env, monkeypatch: pytest.MonkeyPatch):
    models_dir: Path = _isolated_backend_env["models_dir"]
    (models_dir / "active.json").write_text("{broken json", encoding="utf-8")

    monkeypatch.setenv("BACKEND_ADMIN_TOKEN", "tok")
    res = client.post("/model/reload", headers={"X-Admin-Token": "tok"})
    assert res.status_code == 200
    info = res.json()
    assert info["loaded"] is True
    assert info["version"] == "base"
    assert info["error"] is not None
    assert client.post("/predict", json={"url": GOOD}).json()["modelVersion"] == "base"


def test_bad_active_json_on_startup_fails_closed_with_503(_isolated_backend_env):
    models_dir: Path = _isolated_backend_env["models_dir"]
    (models_dir / "active.json").write_text("{broken json", encoding="utf-8")

    info = model_registry.registry.load()
    assert info["loaded"] is False
    assert info["version"] is None
    assert info["error"] is not None

    api_info = client.get("/model/info").json()
    assert api_info["loaded"] is False
    assert api_info["error"] is not None

    resp = client.post("/predict", json={"url": GOOD})
    assert resp.status_code == 503
    assert resp.json() == {"detail": "Model not available"}


def test_features_are_the_16_real_values():
    r = client.post("/predict", json={"url": GOOD})
    assert r.status_code == 200
    feats = r.json()["features"]
    expected = fe.extract_features(GOOD)
    assert [f["name"] for f in feats] == list(fe.FEATURE_COLUMNS)
    assert [f["value"] for f in feats] == [str(expected[c]) for c in fe.FEATURE_COLUMNS]


def test_validation_still_returns_422():
    assert client.post("/predict", json={"url": ""}).status_code == 422
    assert client.post("/predict", json={"url": "https://example.com/" + "a" * 3000}).status_code == 422
    assert client.post("/predict-batch", json={"urls": [GOOD] * 101}).status_code == 422


def test_unhandled_exception_returns_500_without_traceback(monkeypatch: pytest.MonkeyPatch):
    def _explode(_url: str):
        raise RuntimeError("secret internal failure")

    monkeypatch.setattr(services, "analyze_url", _explode)
    resp = client.post("/predict", json={"url": GOOD})
    assert resp.status_code == 500
    assert resp.json() == {"detail": "Internal error"}
    assert "secret internal failure" not in resp.text
    assert "Traceback" not in resp.text


def test_logging_truncates_url_and_strips_query(caplog: pytest.LogCaptureFixture):
    secret_url = "https://example.com/" + ("segment/" * 15) + "?token=super_secret_query_value"
    with caplog.at_level(logging.INFO, logger="backend.services"):
        r = client.post("/predict", json={"url": secret_url})
    assert r.status_code == 200
    assert "super_secret_query_value" not in caplog.text
    assert any("Predicting URL:" in rec.message for rec in caplog.records)


def test_status_version_mismatch_clears_after_manifest_reload(
    _isolated_backend_env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    results_dir = tmp_path / "eval_results"
    results_dir.mkdir()
    (results_dir / "adaptation_events.csv").write_text(
        "window_id,updated,samples_used,model_version\n2,true,50,v2\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(services, "RESULTS_DIR", results_dir)

    before = client.get("/status").json()
    assert before["modelVersion"] == "base"
    assert before["servedVersion"] == "base"
    assert before["lastPipelineVersion"] == "v2"
    assert before["versionMismatch"] is True

    models_dir: Path = _isolated_backend_env["models_dir"]
    adapted_dir = models_dir / "adapted"
    adapted_dir.mkdir()
    joblib.dump(_train_tiny_xgb(list(fe.FEATURE_COLUMNS)), adapted_dir / "model_v2.joblib")
    (models_dir / "active.json").write_text(
        json.dumps(
            {
                "version": "v2",
                "path": "adapted/model_v2.joblib",
                "format": "joblib",
                "updated_at": "2026-12-06T12:00:00Z",
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("BACKEND_ADMIN_TOKEN", "tok")
    reloaded = client.post("/model/reload", headers={"X-Admin-Token": "tok"})
    assert reloaded.status_code == 200
    assert reloaded.json()["version"] == "v2"

    after = client.get("/status").json()
    assert after["modelVersion"] == "v2"
    assert after["servedVersion"] == "v2"
    assert after["lastPipelineVersion"] == "v2"
    assert after["versionMismatch"] is False


def test_real_m1_model_and_extractor_prediction_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    real_model = model_registry.ROOT / "models" / "xgboost_grouped.json"
    real_extractor = model_registry.ROOT / "features" / "feature_extractor.py"
    if not real_model.exists() or real_model.stat().st_size == 0:
        pytest.skip("M1 artifact models/xgboost_grouped.json is absent on this branch; run after merging M1")
    if not real_extractor.exists() or real_extractor.stat().st_size == 0:
        pytest.skip("M1 features/feature_extractor.py is absent on this branch; run after merging M1")

    empty_models_dir = tmp_path / "no_active_manifest"
    empty_models_dir.mkdir()
    monkeypatch.setattr(model_registry, "MODELS_DIR", empty_models_dir)
    monkeypatch.setenv("MODEL_PATH", str(real_model))

    info = model_registry.registry.load()
    assert info["loaded"] is True
    assert info["version"] == "base"
    assert info["source"] == "base"
    assert info["featureCount"] == 16

    r = client.post("/predict", json={"url": GOOD})
    assert r.status_code == 200
    parsed = schemas.URLScanResult.model_validate(r.json())
    assert parsed.modelVersion == "base"
    assert parsed.modelLoaded is True
    assert len(parsed.features) == 16
    assert parsed.explanationSource == "global_feature_importance"
    assert 0.0 <= parsed.phishingProbability <= 1.0


def test_drift_warning_threshold_band(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    results_dir = tmp_path / "eval_results"
    results_dir.mkdir()
    (results_dir / "drift_events.csv").write_text(
        "window_id,drift,score,timestamp,f1,affected_features\n"
        "1,false,0.1874,2026-12-01T10:00:00Z,0.99,\n"
        "2,false,0.1875,2026-12-01T10:05:00Z,0.97,url_length|hostname_length|path_length\n"
        "3,false,0.2499,2026-12-01T10:10:00Z,0.96,url_length|hostname_length|path_length\n"
        "4,true,0.2500,2026-12-01T10:15:00Z,0.85,url_length|hostname_length|path_length|num_digits\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(services, "RESULTS_DIR", results_dir)

    history = client.get("/drift/history").json()
    assert [e["kind"] for e in history] == ["Stable", "Warning", "Warning", "Drift Detected"]

    # Point latest row at a warning window (0.1875) and check /drift/status
    (results_dir / "drift_events.csv").write_text(
        "window_id,drift,score,timestamp,f1,affected_features\n"
        "1,false,0.1250,2026-12-01T10:00:00Z,0.99,\n"
        "2,false,0.1875,2026-12-01T10:05:00Z,0.97,url_length|hostname_length|path_length\n",
        encoding="utf-8",
    )
    status = client.get("/drift/status").json()
    assert status["state"] == "WARNING"
    assert client.get("/status").json()["driftStatus"] == "WARNING"


def test_format_warning_for_unvalidated_url_shapes():
    for plain in (
        "https://www.wikipedia.org",
        "https://www.wikipedia.org/",
        "http://www.wikipedia.org",
        "https://wikipedia.org",
    ):
        res = client.post("/predict", json={"url": plain}).json()
        assert res["formatWarning"] is False, plain

    for unvalidated in (
        "https://www.wikipedia.org/wiki/Python",
        "https://www.wikipedia.org?q=1",
        "https://www.wikipedia.org/#top",
        "https://user@www.wikipedia.org",
        "https://www.wikipedia.org:8080",
    ):
        res = client.post("/predict", json={"url": unvalidated}).json()
        assert res["formatWarning"] is True, unvalidated
        expected = "PHISHING" if res["phishingProbability"] >= 0.5 else "LEGITIMATE"
        assert res["prediction"] == expected


def test_drift_reference_window_follows_model_update(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    (tmp_path / "drift_events.csv").write_text(
        "window_id,drift,score,timestamp,f1,affected_features\n"
        "1,false,0.0,2027-01-01T10:00:00Z,0.99,\n"
        "5,true,0.44,2027-01-01T10:05:00Z,0.28,url_length\n"
        "6,false,0.06,2027-01-01T10:10:00Z,0.95,\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(services, "RESULTS_DIR", tmp_path)
    assert client.get("/drift/status").json()["referenceWindow"] == "Window 1"

    (tmp_path / "adaptation_events.csv").write_text("window_id,updated\n5,true\n", encoding="utf-8")
    assert client.get("/drift/status").json()["referenceWindow"] == "Window 5"

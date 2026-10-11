"""Run from the repo root:  python -m pytest backend"""
from fastapi.testclient import TestClient

from backend.app import app

client = TestClient(app)
GOOD = "https://www.wikipedia.org/"
BAD = "http://192.168.1.5/secure-login/verify-account@update.php"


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
    assert client.post("/predict", json={"url": BAD}).json()["prediction"] == "PHISHING"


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
              "urlsAnalyzed", "lastAdaptation", "modelVersion", "backendConnected"):
        assert k in d
    assert client.get("/model-status").json().keys() == d.keys()


def test_drift_status_and_alias():
    d = client.get("/drift/status").json()
    for k in ("state", "score", "method", "detectedAt", "affectedFeatures",
              "currentWindow", "referenceWindow"):
        assert k in d
    assert client.get("/drift-status").status_code == 200


def test_drift_history():
    d = client.get("/drift/history").json()
    assert d and {"period", "kind", "f1", "note"} <= d[0].keys()
    assert any(e["kind"] == "Adaptation" for e in d)


def test_distributions():
    d = client.get("/drift/distributions").json()
    assert d and {"bin", "reference", "current"} <= d[0]["points"][0].keys()


def test_cors_header():
    r = client.options("/predict", headers={"Origin": "http://localhost:3000",
                                            "Access-Control-Request-Method": "POST"})
    assert r.headers.get("access-control-allow-origin") == "http://localhost:3000"

from fastapi.testclient import TestClient

from backend.app import app

client = TestClient(app, raise_server_exceptions=False)


def test_large_body_is_refused():
    assert client.post("/predict", json={"url": "http://a.com/" + "a" * 400_000}).status_code == 413


def test_invalid_input_is_not_echoed():
    response = client.post("/predict", json={"url": "secret-value"})
    assert response.status_code == 422 and "secret-value" not in response.text


def test_impossible_port_is_refused():
    assert client.post("/predict", json={"url": "http://a.com:99999999/"}).status_code == 422


def test_unknown_host_is_refused():
    assert client.get("/health", headers={"host": "evil.example"}).status_code == 400

import json

from api.main import DEFAULT_MODEL, DEFAULT_THRESHOLD, create_app
from fastapi.testclient import TestClient
import pytest


# Liveness must work even when the model files do not exist.
def test_health_needs_no_model(tmp_path):
    app = create_app(tmp_path / "missing.joblib", tmp_path / "missing.json")
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


# Readiness must be 503 when the model cannot be loaded.
def test_ready_is_503_when_model_is_missing(tmp_path):
    app = create_app(tmp_path / "missing.joblib", tmp_path / "missing.json")
    with TestClient(app) as client:
        response = client.get("/ready")
    assert response.status_code == 503


# Readiness must be 200 with the real artifacts (needs dvc pull).
def test_ready_is_200_with_the_real_model():
    if not DEFAULT_MODEL.exists() or not DEFAULT_THRESHOLD.exists():
        pytest.skip("model files missing: run dvc pull")
    expected = json.loads(DEFAULT_THRESHOLD.read_text())["threshold"]
    with TestClient(create_app()) as client:
        response = client.get("/ready")
    assert response.status_code == 200
    assert response.json()["threshold"] == pytest.approx(expected)

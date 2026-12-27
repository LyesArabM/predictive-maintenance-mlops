from api.main import DEFAULT_MODEL, DEFAULT_THRESHOLD, create_app
from fastapi.testclient import TestClient
import pytest

OVERSTRAIN = {
    "type": "L",
    "air_temperature_k": 300,
    "process_temperature_k": 310,
    "rotational_speed_rpm": 1400,
    "torque_nm": 60,
    "tool_wear_min": 220,
}


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    if not DEFAULT_MODEL.exists() or not DEFAULT_THRESHOLD.exists():
        pytest.skip("model files missing: run dvc pull")
    db = tmp_path_factory.mktemp("metrics") / "p.db"
    with TestClient(create_app(db_path=db)) as test_client:
        yield test_client


def test_metrics_exposes_core_families_after_prediction(client):
    pred_resp = client.post("/v1/predict", json=OVERSTRAIN)
    assert pred_resp.status_code == 200
    level = pred_resp.json()["risk_level"]

    metrics_resp = client.get("/metrics")
    assert metrics_resp.status_code == 200
    assert "text/plain" in metrics_resp.headers["content-type"]

    body = metrics_resp.text
    assert "predictions_total" in body
    assert f'predictions_total{{risk_level="{level}"}}' in body
    assert "http_request_duration_seconds" in body
    assert "prediction_probability" in body
    assert 'path="/metrics"' not in body

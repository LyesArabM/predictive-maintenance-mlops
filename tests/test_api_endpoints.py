import json

from api import store
from api.main import DEFAULT_MODEL, DEFAULT_THRESHOLD, create_app
from api.schemas import MAX_BATCH
from fastapi.testclient import TestClient
import pytest

NORMAL = {
    "type": "M",
    "air_temperature_k": 300,
    "process_temperature_k": 310.5,
    "rotational_speed_rpm": 1500,
    "torque_nm": 40,
    "tool_wear_min": 50,
}
OVERSTRAIN = {
    "type": "L",
    "air_temperature_k": 300,
    "process_temperature_k": 310,
    "rotational_speed_rpm": 1400,
    "torque_nm": 60,
    "tool_wear_min": 220,
}


@pytest.fixture(scope="module")
def ctx(tmp_path_factory):
    if not DEFAULT_MODEL.exists() or not DEFAULT_THRESHOLD.exists():
        pytest.skip("model files missing: run dvc pull")
    db = tmp_path_factory.mktemp("endpoints") / "p.db"
    with TestClient(create_app(db_path=db)) as client:
        yield client, db


def test_batch_returns_one_prediction_per_reading_in_order(ctx):
    client, _ = ctx
    response = client.post("/v1/predict/batch", json={"readings": [NORMAL, OVERSTRAIN]})
    assert response.status_code == 200
    predictions = response.json()["predictions"]
    assert len(predictions) == 2
    assert predictions[0]["flagged"] is False
    assert predictions[1]["flagged"] is True
    assert predictions[0]["prediction_id"] != predictions[1]["prediction_id"]


def test_batch_matches_single_prediction(ctx):
    client, _ = ctx
    single = client.post("/v1/predict", json=OVERSTRAIN)
    assert single.status_code == 200
    batch = client.post("/v1/predict/batch", json={"readings": [OVERSTRAIN]})
    assert batch.status_code == 200
    assert batch.json()["predictions"][0]["failure_probability"] == pytest.approx(
        single.json()["failure_probability"]
    )


def test_batch_logs_one_row_per_reading(ctx):
    client, db = ctx
    before = len(store.read_rows(db))
    response = client.post("/v1/predict/batch", json={"readings": [NORMAL, NORMAL, OVERSTRAIN]})
    assert response.status_code == 200
    assert len(store.read_rows(db)) == before + 3


def test_batch_accepts_the_cap_and_rejects_more(ctx):
    client, _ = ctx
    within_limit = client.post("/v1/predict/batch", json={"readings": [NORMAL] * MAX_BATCH})
    assert within_limit.status_code == 200
    too_many = client.post("/v1/predict/batch", json={"readings": [NORMAL] * (MAX_BATCH + 1)})
    assert too_many.status_code == 422


def test_batch_rejects_empty_list_and_invalid_reading(ctx):
    client, _ = ctx
    empty = client.post("/v1/predict/batch", json={"readings": []})
    assert empty.status_code == 422
    bad = {**NORMAL, "torque_nm": 500}
    invalid = client.post("/v1/predict/batch", json={"readings": [NORMAL, bad]})
    assert invalid.status_code == 422


def test_model_info_reports_threshold_and_assumptions(ctx):
    client, _ = ctx
    response = client.get("/v1/model/info")
    assert response.status_code == 200
    body = response.json()
    expected = json.loads(DEFAULT_THRESHOLD.read_text())
    assert body["threshold"] == pytest.approx(expected["threshold"])
    assert body["cost_ratio"] == expected["cost_ratio"]
    assert body["calibration"] == expected["calibration"]
    assert {"model_version", "alias", "recall_target", "training_metrics"} <= body.keys()
    assert isinstance(body["training_metrics"], dict)


def test_feedback_fills_the_label(ctx):
    client, db = ctx
    prediction = client.post("/v1/predict", json=NORMAL)
    assert prediction.status_code == 200
    prediction_id = prediction.json()["prediction_id"]
    row = next(r for r in store.read_rows(db) if r["prediction_id"] == prediction_id)
    assert row["label"] is None

    response = client.post("/v1/feedback", json={"prediction_id": prediction_id, "label": 1})
    assert response.status_code == 200
    row = next(r for r in store.read_rows(db) if r["prediction_id"] == prediction_id)
    assert row["label"] == 1


def test_feedback_unknown_id_returns_404(ctx):
    client, _ = ctx
    response = client.post("/v1/feedback", json={"prediction_id": "does-not-exist", "label": 0})
    assert response.status_code == 404


def test_feedback_rejects_a_label_other_than_0_or_1(ctx):
    client, _ = ctx
    response = client.post("/v1/feedback", json={"prediction_id": "x", "label": 2})
    assert response.status_code == 422

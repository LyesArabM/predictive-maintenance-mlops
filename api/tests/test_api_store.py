import sqlite3

import pytest
from fastapi.testclient import TestClient

from api import store
from api.main import DEFAULT_MODEL, DEFAULT_THRESHOLD, create_app
from api.schemas import Prediction, Reading

NORMAL = {
    "type": "M",
    "air_temperature_k": 300,
    "process_temperature_k": 310.5,
    "rotational_speed_rpm": 1500,
    "torque_nm": 40,
    "tool_wear_min": 50,
}
READING = Reading(**NORMAL)


def make_prediction(prediction_id="a"):
    return Prediction(
        prediction_id=prediction_id,
        failure_probability=0.1,
        flagged=False,
        risk_level="low",
        threshold=0.21,
        model_version="test",
    )


def test_init_creates_an_empty_table(tmp_path):
    db = tmp_path / "p.db"
    store.init_db(db)
    assert store.read_rows(db) == []


def test_log_and_read_back(tmp_path):
    db = tmp_path / "p.db"
    store.init_db(db)
    store.log_predictions(db, [READING], [make_prediction("a")], latency_ms=1.5)
    rows = store.read_rows(db)
    assert len(rows) == 1
    row = rows[0]
    assert row["prediction_id"] == "a"
    assert row["type"] == "M"
    assert row["flagged"] == 0
    assert row["model_version"] == "test"
    assert row["latency_ms"] == 1.5
    assert row["label"] is None  # nothing has filled the label yet


def test_set_label(tmp_path):
    db = tmp_path / "p.db"
    store.init_db(db)
    store.log_predictions(db, [READING], [make_prediction("a")], latency_ms=1.0)
    assert store.set_label(db, "a", 1) is True
    assert store.read_rows(db)[0]["label"] == 1
    assert store.set_label(db, "unknown-id", 1) is False


def test_duplicate_prediction_id_is_rejected(tmp_path):
    db = tmp_path / "p.db"
    store.init_db(db)
    store.log_predictions(db, [READING], [make_prediction("a")], latency_ms=1.0)
    with pytest.raises(sqlite3.IntegrityError):
        store.log_predictions(db, [READING], [make_prediction("a")], latency_ms=1.0)


@pytest.fixture
def real_files():
    if not DEFAULT_MODEL.exists() or not DEFAULT_THRESHOLD.exists():
        pytest.skip("model files missing: run dvc pull")


def test_predict_writes_exactly_one_row(tmp_path, real_files):
    db = tmp_path / "p.db"
    with TestClient(create_app(db_path=db)) as client:
        body = client.post("/v1/predict", json=NORMAL).json()
    rows = store.read_rows(db)
    assert len(rows) == 1
    assert rows[0]["prediction_id"] == body["prediction_id"]
    assert rows[0]["failure_probability"] == pytest.approx(body["failure_probability"])
    assert rows[0]["latency_ms"] > 0
    assert rows[0]["label"] is None


def test_invalid_input_writes_nothing(tmp_path, real_files):
    db = tmp_path / "p.db"
    with TestClient(create_app(db_path=db)) as client:
        response = client.post("/v1/predict", json={**NORMAL, "torque_nm": 500})
    assert response.status_code == 422
    assert store.read_rows(db) == []


# If the log cannot be written, the prediction must still be returned.
# A directory instead of a file path makes SQLite fail to open the database.
def test_predict_survives_a_broken_log(tmp_path, real_files):
    with TestClient(create_app(db_path=tmp_path)) as client:
        response = client.post("/v1/predict", json=NORMAL)
    assert response.status_code == 200
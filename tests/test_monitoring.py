from api import monitoring, store
from api.main import DEFAULT_MODEL, DEFAULT_THRESHOLD, create_app
from api.schemas import Prediction, Reading
from fastapi.testclient import TestClient
from monitoring.traffic_simulator import build_payload
import numpy as np
import pytest


def _fake_pred(pid: str, flagged: bool) -> Prediction:
    return Prediction(
        prediction_id=pid,
        failure_probability=0.8 if flagged else 0.1,
        flagged=flagged,
        risk_level="high" if flagged else "low",
        threshold=0.21,
        model_version="test",
    )


def test_rolling_recall_none_without_labels(tmp_path):
    db = tmp_path / "p.db"
    store.init_db(db)
    assert monitoring.compute_rolling_recall(db)["recall"] is None


def test_rolling_recall_computes_tp_over_positives(tmp_path):
    db = tmp_path / "p.db"
    store.init_db(db)
    r = Reading(
        type="L",
        air_temperature_k=300,
        process_temperature_k=310,
        rotational_speed_rpm=1500,
        torque_nm=40,
        tool_wear_min=50,
    )
    preds = [
        _fake_pred("p1", True),
        _fake_pred("p2", False),
        _fake_pred("p3", True),
        _fake_pred("p4", False),
    ]
    store.log_predictions(db, [r] * 4, preds, 5.0)
    store.set_label(db, "p1", 1)  # TP
    store.set_label(db, "p2", 1)  # FN
    store.set_label(db, "p3", 0)  # FP
    store.set_label(db, "p4", 0)  # TN
    stats = monitoring.compute_rolling_recall(db, window=10)
    assert stats["labeled_count"] == 4
    assert stats["positives"] == 2
    assert stats["recall"] == pytest.approx(0.5)


def test_ks_drift_detects_shift_and_ignores_identical_data():
    rng = np.random.default_rng(42)
    ref = rng.normal(loc=100.0, scale=10.0, size=(500, 5))
    same = rng.normal(loc=100.0, scale=10.0, size=(200, 5))
    shifted = same.copy()
    shifted[:, 4] += 80.0  # injected shift on tool_wear_min

    assert monitoring.compute_ks_drift(ref, same)["is_drift"] == 0
    res = monitoring.compute_ks_drift(ref, shifted)
    assert res["is_drift"] == 1
    assert res["per_feature"]["tool_wear_min"]["is_drift"] is True


def test_traffic_simulator_drift_stays_in_schema_bounds():
    row = {
        "Type": "L",
        "Air temperature [K]": 309.0,
        "Process temperature [K]": 312.0,
        "Rotational speed [rpm]": 1400,
        "Torque [Nm]": 95.0,
        "Tool wear [min]": 250.0,
    }
    payload = build_payload(row, drift=True)
    validated = Reading(**payload)
    assert validated.tool_wear_min == 300.0
    assert validated.torque_nm == 100.0
    assert validated.air_temperature_k == 310.0


def test_feedback_updates_rolling_recall_gauge(tmp_path):
    if not DEFAULT_MODEL.exists() or not DEFAULT_THRESHOLD.exists():
        pytest.skip("model files missing: run dvc pull")
    db = tmp_path / "p.db"
    with TestClient(create_app(db_path=db)) as client:
        overstrain = {
            "type": "L",
            "air_temperature_k": 300,
            "process_temperature_k": 310,
            "rotational_speed_rpm": 1400,
            "torque_nm": 60,
            "tool_wear_min": 220,
        }
        pred = client.post("/v1/predict", json=overstrain).json()
        fb = client.post("/v1/feedback", json={"prediction_id": pred["prediction_id"], "label": 1})
        assert fb.status_code == 200
        metrics_text = client.get("/metrics").text
        assert "rolling_recall 1.0" in metrics_text

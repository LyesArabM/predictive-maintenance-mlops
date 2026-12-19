from pathlib import Path

import pandas as pd
import pytest

MODEL = Path("models/final_model.joblib")
pytestmark = pytest.mark.skipif(not MODEL.exists(), reason="model missing (run dvc pull)")

RAW = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
LEAK = ["TWF", "HDF", "PWF", "OSF", "RNF"]


@pytest.fixture(scope="module")
def model():
    import joblib

    return joblib.load(MODEL)


def rows():
    return pd.DataFrame(
        [
            ["M", 300, 310.5, 1500, 40, 50],  # normal
            ["L", 300, 310, 1400, 60, 220],  # overstrain
        ],
        columns=RAW,
    )


def test_model_expects_exactly_the_six_raw_columns(model):
    assert list(model.feature_names_in_) == RAW


def test_no_leakage_column_in_model_inputs(model):
    assert set(model.feature_names_in_).isdisjoint(LEAK)


def test_predict_proba_shape_and_range(model):
    p = model.predict_proba(rows())
    assert p.shape == (2, 2)
    assert ((p >= 0) & (p <= 1)).all()


def test_overstrain_scores_higher_than_normal(model):
    p = model.predict_proba(rows())[:, 1]
    assert p[1] > p[0]


def test_missing_column_is_rejected(model):
    with pytest.raises((KeyError, ValueError)):
        model.predict_proba(rows().drop(columns=["Torque [Nm]"]))
from pathlib import Path

import pandas as pd
import pytest

from predictive_maintenance_mlops.modeling.train import DROP
from predictive_maintenance_mlops.validate_data import FLAGS, validate_dataframe

TRAIN = Path(__file__).resolve().parents[1] / "data" / "processed" / "train.csv"


@pytest.fixture(scope="module")
def train_df():
    if TRAIN.exists():
        return pd.read_csv(TRAIN)
    pytest.skip("train.csv missing: run dvc pull")


def valid_frame():
    rows = 50
    data = {
        "UDI": range(1, rows + 1),
        "Product ID": [f"L{i:04d}" for i in range(rows)],
        "Type": ["L", "M", "H", "L", "M"] * 10,
        "Air temperature [K]": [300.0] * rows,
        "Process temperature [K]": [310.0] * rows,
        "Rotational speed [rpm]": [1500] * rows,
        "Torque [Nm]": [40.0] * rows,
        "Tool wear [min]": [50] * rows,
        "Machine failure": [1, 1] + [0] * 48,
    }
    data.update({flag: [0] * rows for flag in FLAGS})
    return pd.DataFrame(data)


def test_real_train_file_is_valid(train_df):
    assert validate_dataframe(train_df)["valid"]


def test_valid_frame_passes():
    assert validate_dataframe(valid_frame())["valid"]


def test_torque_out_of_range_fails():
    df = valid_frame()
    df.loc[df.index[0], "Torque [Nm]"] = 500.0
    result = validate_dataframe(df, check_rate=False)
    assert not result["valid"]
    assert "expect_column_values_to_be_between" in result["failures"]


def test_unknown_type_fails():
    df = valid_frame()
    df.loc[df.index[0], "Type"] = "X"
    result = validate_dataframe(df, check_rate=False)
    assert not result["valid"]
    assert "expect_column_values_to_be_in_set" in result["failures"]


def test_missing_column_fails():
    df = valid_frame().drop(columns=["Torque [Nm]"])
    result = validate_dataframe(df, check_rate=False)
    assert not result["valid"]
    assert "expect_table_columns_to_match_set" in result["failures"]


def test_extra_column_fails():
    df = valid_frame()
    df["surprise"] = 1
    result = validate_dataframe(df, check_rate=False)
    assert not result["valid"]
    assert "expect_table_columns_to_match_set" in result["failures"]


def test_missing_value_fails():
    df = valid_frame()
    df.loc[df.index[0], "Air temperature [K]"] = None
    result = validate_dataframe(df, check_rate=False)
    assert not result["valid"]
    assert "expect_column_values_to_not_be_null" in result["failures"]


def test_wrong_dtype_fails():
    df = valid_frame()
    df["Rotational speed [rpm]"] = df["Rotational speed [rpm]"].astype(float)
    result = validate_dataframe(df, check_rate=False)
    assert not result["valid"]
    assert "expect_column_values_to_be_of_type" in result["failures"]


def test_drop_list_covers_leakage_and_ids():
    assert set(FLAGS) <= set(DROP)
    assert {"UDI", "Product ID"} <= set(DROP)

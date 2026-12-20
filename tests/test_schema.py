from pathlib import Path

import pandas as pd
from pandera.errors import SchemaErrors
import pytest

from predictive_maintenance_mlops.modeling.train import DROP
from predictive_maintenance_mlops.validate_data import FLAGS, build_schema

TRAIN = Path(__file__).resolve().parents[1] / "data" / "processed" / "train.csv"


@pytest.fixture(scope="module")
def train_df():
    if not TRAIN.exists():
        pytest.skip("train.csv missing: run dvc pull")
    return pd.read_csv(TRAIN)


def small(df):
    return df.head(50).copy()


def test_real_train_file_is_valid(train_df):
    build_schema().validate(train_df, lazy=True)


def test_small_valid_frame_passes(train_df):
    build_schema(check_rate=False).validate(small(train_df), lazy=True)


def test_torque_out_of_range_fails(train_df):
    df = small(train_df)
    df.loc[df.index[0], "Torque [Nm]"] = 500.0
    with pytest.raises(SchemaErrors):
        build_schema(check_rate=False).validate(df, lazy=True)


def test_unknown_type_fails(train_df):
    df = small(train_df)
    df.loc[df.index[0], "Type"] = "X"
    with pytest.raises(SchemaErrors):
        build_schema(check_rate=False).validate(df, lazy=True)


def test_missing_column_fails(train_df):
    df = small(train_df).drop(columns=["Torque [Nm]"])
    with pytest.raises(SchemaErrors):
        build_schema(check_rate=False).validate(df, lazy=True)


def test_extra_column_fails(train_df):
    df = small(train_df)
    df["surprise"] = 1
    with pytest.raises(SchemaErrors):
        build_schema(check_rate=False).validate(df, lazy=True)


def test_missing_value_fails(train_df):
    df = small(train_df)
    df.loc[df.index[0], "Air temperature [K]"] = None
    with pytest.raises(SchemaErrors):
        build_schema(check_rate=False).validate(df, lazy=True)


def test_drop_list_covers_leakage_and_ids():
    assert set(FLAGS) <= set(DROP)
    assert {"UDI", "Product ID"} <= set(DROP)

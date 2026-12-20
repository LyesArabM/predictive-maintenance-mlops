from pathlib import Path

import pandas as pd
import pytest

TRAIN = Path("data/processed/train.csv")
TEST = Path("data/processed/test.csv")

pytestmark = pytest.mark.skipif(
    not (TRAIN.exists() and TEST.exists()), reason="processed data missing (run dvc pull)"
)


def load():
    return pd.read_csv(TRAIN), pd.read_csv(TEST)


def test_no_row_in_both_train_and_test():
    train, test = load()
    if "UDI" in train.columns:
        assert set(train["UDI"]).isdisjoint(set(test["UDI"]))
    else:
        assert len(train.merge(test, how="inner")) == 0


def test_failure_rate_is_similar_in_both_files():
    train, test = load()
    gap = abs(train["Machine failure"].mean() - test["Machine failure"].mean())
    assert gap < 0.005


def test_split_sizes():
    train, test = load()
    assert len(train) == 8000
    assert len(test) == 2000

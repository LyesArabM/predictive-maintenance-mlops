import numpy as np
import pandas as pd
import pytest

from predictive_maintenance_mlops.features import (
    AIR,
    DERIVED_NAMES,
    PROC,
    RPM,
    TORQUE,
    WEAR,
    DerivedFeatures,
)


def make_rows():
    return pd.DataFrame(
        {
            "Type": ["M", "L", "M"],
            AIR: [300.0, 300.0, 302.0],
            PROC: [310.5, 310.0, 309.5],
            RPM: [1500, 1400, 1300],
            TORQUE: [40.0, 60.0, 40.0],
            WEAR: [50, 220, 50],
        }
    )


def test_derived_values_match_hand_computation():
    out = DerivedFeatures().fit_transform(make_rows())
    assert out["temp_diff"].tolist() == pytest.approx([10.5, 10.0, 7.5])
    assert out["power"].tolist() == pytest.approx([2000 * np.pi, 2800 * np.pi, 5200 * np.pi / 3])
    assert out["strain"].tolist() == pytest.approx([2000.0, 13200.0, 2000.0])


def test_adds_exactly_three_columns_and_keeps_originals():
    rows = make_rows()
    out = DerivedFeatures().fit_transform(rows)
    assert list(out.columns) == list(rows.columns) + DERIVED_NAMES


def test_input_is_not_modified():
    rows = make_rows()
    before = rows.copy()
    DerivedFeatures().fit_transform(rows)
    pd.testing.assert_frame_equal(rows, before)

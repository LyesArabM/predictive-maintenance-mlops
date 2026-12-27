from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

# SQLite column name -> training CSV column name (numeric features only).
NUMERIC_FEATURES: dict[str, str] = {
    "air_temperature_k": "Air temperature [K]",
    "process_temperature_k": "Process temperature [K]",
    "rotational_speed_rpm": "Rotational speed [rpm]",
    "torque_nm": "Torque [Nm]",
    "tool_wear_min": "Tool wear [min]",
}


def compute_rolling_recall(db_path: str | Path, window: int = 200) -> dict:
    """Compute rolling recall on the last `window` labeled prediction rows."""
    db_path = Path(db_path)
    if not db_path.exists():
        return {"labeled_count": 0, "positives": 0, "recall": None}
    with sqlite3.connect(db_path, timeout=10) as con:
        rows = con.execute(
            """
            SELECT flagged, label
            FROM predictions
            WHERE label IS NOT NULL
            ORDER BY rowid DESC
            LIMIT ?
            """,
            (int(window),),
        ).fetchall()
    if not rows:
        return {"labeled_count": 0, "positives": 0, "recall": None}
    positives = sum(1 for _, label in rows if label == 1)
    if positives == 0:
        return {"labeled_count": len(rows), "positives": 0, "recall": None}
    true_positives = sum(1 for flagged, label in rows if flagged == 1 and label == 1)
    return {
        "labeled_count": len(rows),
        "positives": positives,
        "recall": true_positives / positives,
    }


def load_reference_matrix(path: str | Path) -> tuple[np.ndarray, list[str]]:
    """Load the reference numeric feature matrix from CSV."""
    cols = list(NUMERIC_FEATURES.values())
    df = pd.read_csv(path, usecols=cols)
    return df.to_numpy(dtype=float), list(NUMERIC_FEATURES.keys())


def load_recent_matrix(db_path: str | Path, window: int = 200) -> np.ndarray:
    """Load the last `window` logged numeric readings from SQLite."""
    db_path = Path(db_path)
    if not db_path.exists():
        return np.empty((0, len(NUMERIC_FEATURES)), dtype=float)
    cols_sql = ", ".join(NUMERIC_FEATURES.keys())
    with sqlite3.connect(db_path, timeout=10) as con:
        rows = con.execute(
            f"SELECT {cols_sql} FROM predictions ORDER BY rowid DESC LIMIT ?",
            (int(window),),
        ).fetchall()
    if not rows:
        return np.empty((0, len(NUMERIC_FEATURES)), dtype=float)
    return np.asarray(rows, dtype=float)


def compute_ks_drift(
    reference: np.ndarray,
    recent: np.ndarray,
    feature_names: list[str] | None = None,
    p_val: float = 0.05,
) -> dict:
    """Run two-sample KS drift test with Bonferroni correction (same math as KSDrift)."""
    names = feature_names or list(NUMERIC_FEATURES.keys())
    if len(recent) == 0 or len(reference) == 0:
        return {
            "backend": "scipy-ks",
            "is_drift": 0,
            "n_reference": len(reference),
            "n_recent": len(recent),
            "p_val_threshold": p_val / max(len(names), 1),
            "per_feature": {},
        }
    threshold = p_val / len(names)
    per_feature: dict[str, dict] = {}
    any_drift = False
    for idx, name in enumerate(names):
        res = ks_2samp(reference[:, idx], recent[:, idx])
        feature_drift = bool(res.pvalue < threshold)
        any_drift = any_drift or feature_drift
        per_feature[name] = {
            "statistic": round(float(res.statistic), 5),
            "p_value": float(res.pvalue),
            "is_drift": feature_drift,
        }
    return {
        "backend": "scipy-ks",
        "is_drift": int(any_drift),
        "n_reference": len(reference),
        "n_recent": len(recent),
        "p_val_threshold": threshold,
        "per_feature": per_feature,
    }

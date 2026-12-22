"""S2.8: final evaluation on the test set. RUN ONCE: model, calibration and threshold are frozen."""

import json
import os
from pathlib import Path

from dotenv import load_dotenv
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    fbeta_score,
    precision_score,
    recall_score,
)

TARGET = "Machine failure"
FEATURES = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
OUT = Path("reports/test_metrics.json")
N_BOOT, SEED = 1000, 42
KEYS = ["pr_auc", "recall", "precision", "f2", "brier"]


def metrics(y, p, t):
    pred = (p >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "pr_auc": float(average_precision_score(y, p)) if y.sum() > 0 else None,
        "recall": float(recall_score(y, pred, zero_division=0)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "f2": float(fbeta_score(y, pred, beta=2, zero_division=0)),
        "brier": float(brier_score_loss(y, p)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def by_group(df, y, p, t, col):
    out = {}
    for g, sub in df.groupby(col, observed=True):
        i = sub.index.to_numpy()
        out[str(g)] = {"n": len(i), "positives": int(y[i].sum()), **metrics(y[i], p[i], t)}
    return out


def main():
    if OUT.exists():
        raise SystemExit(f"{OUT} exists: the test set was already evaluated. Do not re-run it.")
    load_dotenv()

    test = pd.read_csv("data/processed/test.csv").reset_index(drop=True)
    y = test[TARGET].to_numpy()
    model = joblib.load("models/final_model.joblib")
    with open("reports/threshold.json") as f:
        t = json.load(f)["threshold"]
    p = model.predict_proba(test[FEATURES])[:, 1]

    point = metrics(y, p, t)

    # 95% bootstrap confidence intervals (resample test rows)
    rng = np.random.default_rng(SEED)
    boots = {k: [] for k in KEYS}
    for _ in range(N_BOOT):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].sum() == 0:
            continue
        m = metrics(y[idx], p[idx], t)
        for k in KEYS:
            boots[k].append(m[k])
    ci = {
        k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in boots.items()
    }

    test["wear_bucket"] = pd.cut(
        test["Tool wear [min]"], [-1, 100, 200, np.inf], labels=["0-100", "100-200", ">200"]
    )
    result = {
        "threshold": t,
        "n_test": len(y),
        "n_positives": int(y.sum()),
        "metrics": point,
        "ci95": ci,
        "by_type": by_group(test, y, p, t, "Type"),
        "by_wear": by_group(test, y, p, t, "wear_bucket"),
        "note": "Test set evaluated once, after model, calibration and threshold were frozen.",
    }
    OUT.write_text(json.dumps(result, indent=2))
    print(
        json.dumps({k: result[k] for k in ["n_test", "n_positives", "metrics", "ci95"]}, indent=2)
    )

    if os.getenv("MLFLOW_TRACKING_URI", "").startswith("http"):
        import mlflow

        mlflow.set_experiment("test_evaluation")
        with mlflow.start_run(run_name="final_test"):
            mlflow.log_metrics({f"test_{k}": point[k] for k in KEYS if point[k] is not None})
            mlflow.log_artifact(str(OUT))


if __name__ == "__main__":
    main()

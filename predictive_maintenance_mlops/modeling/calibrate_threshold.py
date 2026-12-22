"""S2.6: cost-optimal threshold + final calibrated model (train only)."""

import json
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold, cross_val_predict

TARGET = "Machine failure"
FEATURES = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
RATIOS = [2, 5, 10, 20, 50]
MAIN_RATIO, RECALL_TARGET = 10, 0.80  # assumptions: label them as such everywhere
THR = np.round(np.arange(0.01, 1.0, 0.01), 2)


def make_model(base, method, cv=3):
    """Fresh untrained copy; wrapped in a calibrator unless method == 'none'."""
    if method == "none":
        return clone(base)
    return CalibratedClassifierCV(clone(base), method=method, cv=cv)


def cost_curve(y, p, ratio):
    """Cost = ratio * FN + FP for every threshold in THR."""
    out = []
    for t in THR:
        pred = p >= t
        fn = ((~pred) & (y == 1)).sum()
        fp = (pred & (y == 0)).sum()
        out.append(ratio * fn + fp)
    return np.array(out)


def pick(cost, tol=0.05):
    """Middle of the flat low-cost zone, snapped to the threshold grid."""
    zone = THR[cost <= cost.min() * (1 + tol)]
    med = np.median(zone)
    return float(THR[np.argmin(np.abs(THR - med))])


def main():
    with open("params.yaml") as f:
        params = yaml.safe_load(f)["calibration"]
    train = pd.read_csv("data/processed/train.csv")
    X, y = train[FEATURES], train[TARGET].to_numpy()
    base = joblib.load("models/model.joblib")
    model = make_model(base, params["method"], params["cv"])

    # out-of-fold probabilities: each row predicted by a model that never saw it
    oof = cross_val_predict(
        model,
        X,
        y,
        method="predict_proba",
        cv=StratifiedKFold(5, shuffle=True, random_state=42),
    )[:, 1]

    sens = {r: pick(cost_curve(y, oof, r)) for r in RATIOS}
    t = sens[MAIN_RATIO]
    details = {}
    for r, th in sens.items():
        pred = oof >= th
        tp = int((pred & (y == 1)).sum())
        fp = int((pred & (y == 0)).sum())
        fn = int(((~pred) & (y == 1)).sum())
        details[str(r)] = {
            "threshold": th,
            "recall": tp / (tp + fn),
            "precision": tp / (tp + fp) if (tp + fp) else None,
            "flag_rate": float(pred.mean()),
            "fn": fn,
            "fp": fp,
        }

    # recall check: lower the threshold if recall is below the target
    recall = np.array([((oof >= th) & (y == 1)).sum() / (y == 1).sum() for th in THR])
    i = int(np.argmin(np.abs(THR - t)))
    if recall[i] < RECALL_TARGET:
        ok = THR[recall >= RECALL_TARGET]
        if len(ok):
            t = float(min(t, ok.max()))
    recall_at_t = float(recall[int(np.argmin(np.abs(THR - t)))])

    Path("reports/figures").mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(5, 4))
    plt.plot(RATIOS, [sens[r] for r in RATIOS], marker="o")
    plt.xscale("log")
    plt.xlabel("cost ratio FN/FP (assumption)")
    plt.ylabel("chosen threshold")
    plt.savefig("reports/figures/threshold_sensitivity.png", dpi=150, bbox_inches="tight")

    Path("reports/threshold.json").write_text(
        json.dumps(
            {
                "threshold": t,
                "cost_ratio": MAIN_RATIO,
                "recall_target": RECALL_TARGET,
                "oof_recall_at_threshold": recall_at_t,
                "sensitivity": {str(k): v for k, v in sens.items()},
                "calibration": params["method"],
            },
            indent=2,
        )
    )

    # final calibrated model fitted on the whole train set
    Path("models").mkdir(exist_ok=True)
    final = make_model(base, params["method"], params["cv"]).fit(X, y)
    joblib.dump(final, "models/final_model.joblib")
    print("threshold =", t, "| oof recall =", round(recall_at_t, 3))


if __name__ == "__main__":
    main()

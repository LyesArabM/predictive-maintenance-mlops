"""S2.5: compare none / sigmoid / isotonic with repeated stratified CV (train only)."""
import json
import os
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.model_selection import RepeatedStratifiedKFold

TARGET = "Machine failure"
FEATURES = ["Type", "Air temperature [K]", "Process temperature [K]",
            "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]
METHODS = ["none", "sigmoid", "isotonic"]


def make_model(base, method, cv=3):
    """Fresh untrained copy; wrapped in a calibrator unless method == 'none'."""
    if method == "none":
        return clone(base)
    return CalibratedClassifierCV(clone(base), method=method, cv=cv)


def main():
    train = pd.read_csv("data/processed/train.csv")
    X, y = train[FEATURES], train[TARGET].to_numpy()
    base = joblib.load("models/model.joblib")

    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42)
    results, pooled = {}, {}

    for m in METHODS:
        briers, praucs = [], []
        p_rep0 = np.full(len(y), np.nan)            # one prediction per row (1st repeat)
        for i, (tr, te) in enumerate(cv.split(X, y)):
            model = make_model(base, m).fit(X.iloc[tr], y[tr])
            p = model.predict_proba(X.iloc[te])[:, 1]
            briers.append(brier_score_loss(y[te], p))
            praucs.append(average_precision_score(y[te], p))
            if i < 5:
                p_rep0[te] = p
        results[m] = {
            "brier_mean": float(np.mean(briers)), "brier_std": float(np.std(briers)),
            "pr_auc_mean": float(np.mean(praucs)), "pr_auc_std": float(np.std(praucs)),
        }
        pooled[m] = p_rep0
        print(m, results[m])

    # rule: lowest Brier; if sigmoid and isotonic are within one std of each other, take sigmoid
    best = min(METHODS, key=lambda k: results[k]["brier_mean"])
    if best in ("sigmoid", "isotonic"):
        s, i = results["sigmoid"], results["isotonic"]
        if abs(s["brier_mean"] - i["brier_mean"]) <= max(s["brier_std"], i["brier_std"]):
            best = "sigmoid"
    print("CHOICE:", best)

    # reliability curve (quantile bins because only ~3.4% positives)
    Path("reports/figures").mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "k--", label="perfect")
    for m in METHODS:
        frac, mean_p = calibration_curve(y, pooled[m], n_bins=10, strategy="quantile")
        ax.plot(mean_p, frac, marker="o", label=m)
    ax.set_xlabel("predicted probability")
    ax.set_ylabel("observed failure rate")
    ax.legend()
    fig.savefig("reports/figures/calibration_curve.png", dpi=150, bbox_inches="tight")

    Path("reports/calibration.json").write_text(
        json.dumps({"results": results, "chosen": best}, indent=2)
    )

    if os.getenv("MLFLOW_TRACKING_URI"):
        import mlflow

        mlflow.set_experiment("calibration")
        for m, r in results.items():
            with mlflow.start_run(run_name=f"calib_{m}"):
                mlflow.log_param("method", m)
                mlflow.log_metrics({"brier_mean": r["brier_mean"],
                                    "pr_auc_mean": r["pr_auc_mean"]})
                mlflow.log_artifact("reports/figures/calibration_curve.png")


if __name__ == "__main__":
    main()
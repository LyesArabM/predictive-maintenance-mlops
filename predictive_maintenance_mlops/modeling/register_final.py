import json
import os

import joblib
import mlflow
import mlflow.sklearn
import yaml

from predictive_maintenance_mlops.modeling.train import TRUSTED_TYPES

MODEL = "ai4i-failure-model"

# scikit-learn's own calibration classes, needed because the saved model is a CalibratedClassifierCV
CALIBRATION_TYPES = [
    "sklearn.calibration._CalibratedClassifier",
    "sklearn.calibration._SigmoidCalibration",
]


def main():
    # Stop early if MLflow is not pointing at the remote server (DagsHub),
    # otherwise the new version would land in a local database and the gate would not find it.
    uri = os.getenv("MLFLOW_TRACKING_URI", "")
    if not uri.startswith("http"):
        raise SystemExit(
            "MLFLOW_TRACKING_URI is not set to a remote server. Run `source .env` first."
        )

    with open("params.yaml") as f:
        method = yaml.safe_load(f)["calibration"]["method"]
    with open("reports/calibration.json") as f:
        cal = json.load(f)["results"][method]
    with open("reports/threshold.json") as f:
        thr = json.load(f)
    final = joblib.load("models/final_model.joblib")

    mlflow.set_experiment("calibrated_final")
    with mlflow.start_run(run_name=f"final_{method}"):
        mlflow.log_param("calibration", method)
        mlflow.log_param("threshold", thr["threshold"])
        mlflow.log_param("cost_ratio", thr["cost_ratio"])
        mlflow.log_metrics(
            {
                "pr_auc_mean": cal["pr_auc_mean"],  # cross-validation numbers from S2.5
                "brier_mean": cal["brier_mean"],
            }
        )
        mlflow.sklearn.log_model(
            final,
            name="model",
            serialization_format="skops",
            skops_trusted_types=list(TRUSTED_TYPES) + CALIBRATION_TYPES,
            registered_model_name=MODEL,
        )
    print(f"Registered a new version of '{MODEL}' (calibration: {method}).")


if __name__ == "__main__":
    main()

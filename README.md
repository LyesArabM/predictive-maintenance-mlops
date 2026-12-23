# predictive-maintenance-mlops

<a target="_blank" href="https://cookiecutter-data-science.drivendata.org/">
    <img src="https://img.shields.io/badge/CCDS-Project%20template-328F97?logo=cookiecutter" />
</a>

An end-to-end MLOps project for predictive maintenance: a reproducible pipeline (DVC, DagsHub, MLflow, Prefect) that trains, calibrates and selects a failure-prediction model on the AI4I 2020 dataset (UCI, S. Matzka, 2020).

> **Synthetic-data notice.** The dataset is synthetic and its failures follow explicit rules, so near-perfect scores prove little about real plants. All numbers below are measured on this dataset only. The data has no time axis, so this is a failure classifier, not an early-warning system.

## Reproduce

```bash
git clone https://github.com/LyesArabM/predictive-maintenance-mlops.git
cd predictive-maintenance-mlops
uv venv --python 3.12
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
source .venv/bin/activate
uv pip install -r requirements.txt

# DVC remote credentials (DagsHub token, never committed)
dvc remote modify origin --local auth basic
dvc remote modify origin --local user <dagshub-username>
dvc remote modify origin --local password <dagshub-token>

dvc pull
dvc repro
```

To log to MLflow and run the promotion gate, create a `.env` file with
`MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME` and `MLFLOW_TRACKING_PASSWORD`,
then run `python flows/pipeline.py` (it chains `dvc repro` and the promotion gate; the test-set evaluation is excluded on purpose, it is a one-off step).

## Run the API locally

The FastAPI service loads the calibrated model and threshold produced by the
pipeline. After running `dvc pull` or `dvc repro`, install the pinned project
dependencies:

```bash
uv pip install -r requirements.txt
```

Start the development server from the repository root:

```bash
uvicorn api.main:app --reload
```

The interactive API reference is powered by Scalar and available at
`http://127.0.0.1:8000/docs`. Swagger UI and ReDoc are disabled; the reference
is generated from the OpenAPI contract, including endpoint behavior and model
field constraints.

| Endpoint | Purpose |
|---|---|
| `GET /health` | Confirms the API process is running. |
| `GET /ready` | Confirms the model and threshold loaded; returns HTTP 503 otherwise. |
| `POST /v1/predict` | Validates one machine reading and returns its failure probability, threshold flag, risk level, model version, and prediction ID. |
| `POST /v1/predict/batch` | Scores 1 to 100 readings in one request. |
| `GET /v1/model/info` | Reports the loaded model version, alias, threshold assumptions, calibration, and training metrics. |
| `POST /v1/feedback` | Adds an observed 0/1 outcome to a logged prediction. |

Example prediction request:

```bash
curl -X POST http://127.0.0.1:8000/v1/predict \
  -H "Content-Type: application/json" \
  -d '{"type":"L","air_temperature_k":300,"process_temperature_k":310,"rotational_speed_rpm":1500,"torque_nm":40,"tool_wear_min":50}'
```

Predictions are logged to `data/predictions.db` by default; this file is local
and is not committed. The model, threshold, database path, and reported model
version can be configured with `MODEL_PATH`, `THRESHOLD_PATH`, `PREDICTION_DB`,
`METRICS_PATH`, `MODEL_VERSION`, and `MODEL_ALIAS`. The API currently has no
authentication and is intended for local development.

Run the API tests with the development dependencies installed:

```bash
pytest tests -q
```

## Pipeline

`split` (stratified train/test) → `validate` (Great Expectations schema checks on both splits) → `train` (4 experiments, 5-fold × 3-repeat stratified CV) → `calibrate_threshold` (calibrated final model and cost-optimal threshold).

## Model selection (cross-validation on the train set)

| Experiment | PR-AUC (mean ± std) |
|---|---|
| logreg_raw | 0.414 ± 0.047 |
| logreg_derived | 0.431 ± 0.043 |
| xgboost_raw | 0.749 ± 0.043 |
| **xgboost_derived (best)** | **0.864 ± 0.035** |

Derived features add 0.115 PR-AUC for XGBoost (a real effect); for logistic regression the gain is within fold-to-fold noise (about 0.04).

## Calibration

XGBoost is trained with `scale_pos_weight`, which inflates its probabilities. I compared no calibration, sigmoid and isotonic with the same repeated stratified CV (train only):

| Method | Brier | PR-AUC |
|---|---|---|
| none | 0.0130 ± 0.0021 | 0.8637 |
| **sigmoid (chosen)** | **0.0093 ± 0.0015** | 0.8734 |
| isotonic | 0.0092 ± 0.0016 | 0.8710 |

Sigmoid and isotonic are within one standard deviation of each other, so I took sigmoid: simpler, and less prone to overfitting with about 270 positives. PR-AUC differences are inside the noise, so calibration changes the probabilities, not the ranking.

## Decision threshold

The threshold comes from a cost analysis on out-of-fold train predictions: `cost = ratio × false negatives + false positives`.

- **Cost ratio 10 and minimum recall 0.80 are assumptions**, not measured values.
- Chosen threshold: **0.21**, with out-of-fold recall 0.845.
- Sensitivity (ratio → threshold): 2 → 0.43, 5 → 0.29, 10 → 0.21, 20 → 0.04, 50 → 0.01. The threshold is stable for ratios 2 to 10 but drops sharply above 10, so it depends on the cost assumption.
- Risk levels: high ≥ 0.21, medium from 0.105 to 0.21, low below 0.105.

## Promotion gate

A challenger replaces the champion only if its mean cross-validated PR-AUC is higher by at least 0.02 (an assumed margin, about half the fold-to-fold standard deviation). Within that margin it wins only if its Brier score is lower and both runs logged one; otherwise the champion stays. Version 2 (sigmoid-calibrated) was promoted manually once: its PR-AUC gain (+0.01) is inside the margin, but the threshold and risk levels require calibrated probabilities. From now on the gate decides.

## Test-set results

The test set was used **once**, after the model, calibration and threshold were frozen (threshold 0.21; the cost ratio of 10 is an assumption). It has 2,000 rows and **68 positives** (3.4 %). Intervals are 95 % bootstrap intervals (1,000 resamples of the test rows).

| Metric | Value | 95 % CI |
|---|---|---|
| PR-AUC | 0.864 | 0.789 to 0.927 |
| Recall | 0.853 | 0.758 to 0.934 |
| Precision | 0.734 | 0.633 to 0.833 |
| F2 | 0.826 | 0.744 to 0.891 |
| Brier | 0.0097 | 0.0062 to 0.0135 |

Confusion matrix at threshold 0.21: TN 1,911, FP 21, FN 10, TP 58. These results are consistent with the cross-validation estimates on the train set (PR-AUC 0.87, out-of-fold recall 0.845).

**Breakdown (descriptive only, few positives per group):**

| Group | Rows | Positives | Recall | Precision |
|---|---|---|---|---|
| Type L | 1,200 | 47 | 0.915 | 0.741 |
| Type M | 600 | 17 | 0.765 | 0.765 |
| Type H | 200 | 4 | 0.500 | 0.500 |
| Wear 0 to 100 min | 953 | 20 | 1.000 | 0.769 |
| Wear 100 to 200 min | 885 | 20 | 0.950 | 0.704 |
| Wear above 200 min | 162 | 28 | 0.679 | 0.731 |

Type H has only 4 positives, so its figures are not interpretable. Nine of the ten missed failures fall in the wear bucket above 200 minutes, where the model is clearly weaker (Brier 0.069).

## Limitations

Synthetic data, rule-based failures, 68 test positives (wide confidence intervals), no time axis. The dataset is synthetic, so none of these numbers say how the model would behave on a real plant.

## Project Organization

```
├── LICENSE            <- Open-source license if one is chosen
├── Makefile           <- Makefile with convenience commands like `make data` or `make train`
├── README.md          <- The top-level README for developers using this project.
├── data
│   ├── external       <- Data from third party sources.
│   ├── interim        <- Intermediate data that has been transformed.
│   ├── processed      <- The final, canonical data sets for modeling.
│   └── raw            <- The original, immutable data dump.
│
├── docs               <- A default mkdocs project; see www.mkdocs.org for details
│
├── dvc.yaml           <- DVC pipeline: split, validate, train, calibrate_threshold
├── params.yaml        <- Parameters (split, training, XGBoost, calibration, promotion gate)
│
├── flows
│   └── pipeline.py    <- Prefect flow: dvc repro + promotion gate
│
├── mcp_server         <- MCP server exposing the model (planned)
│
├── models             <- Trained and serialized models
│
├── notebooks          <- Jupyter notebooks. Naming convention is a number (for ordering),
│                         the creator's initials, and a short `-` delimited description, e.g.
│                         `1.0-jqp-initial-data-exploration`.
│
├── pyproject.toml     <- Project configuration file with package metadata for 
│                         predictive_maintenance_mlops and configuration for tools like ruff
│
├── references         <- Data dictionaries, manuals, and all other explanatory materials.
│
├── reports            <- Metrics (JSON) and figures produced by the pipeline
│   └── figures        <- Generated graphics and figures to be used in reporting
│
├── requirements.txt   <- Pinned dependencies for reproducing the environment
│
└── predictive_maintenance_mlops   <- Source code for use in this project.
    │
    ├── __init__.py             <- Makes predictive_maintenance_mlops a Python module
    │
    ├── config.py               <- Store useful variables and configuration
    │
    ├── dataset.py              <- Scripts to download or generate data
    │
    ├── features.py             <- Code to create features for modeling
    │
    ├── modeling                
    │   ├── __init__.py 
    │   ├── train.py               <- Train the four experiments, log to MLflow
    │   ├── calibrate.py           <- Compare none / sigmoid / isotonic calibration
    │   ├── calibrate_threshold.py <- Cost-optimal threshold and calibrated final model
    │   ├── register_final.py      <- Register the calibrated model in the MLflow registry
    │   ├── promote.py             <- Promotion gate (champion / challenger)
    │   ├── evaluate_test.py       <- One-off final evaluation on the test set
    │   └── predict.py             <- Code to run model inference with trained models (template)
    │
    └── plots.py                <- Code to create visualizations
```
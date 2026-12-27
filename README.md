# predictive-maintenance-mlops

<a target="_blank" href="https://cookiecutter-data-science.drivendata.org/">
    <img src="https://img.shields.io/badge/CCDS-Project%20template-328F97?logo=cookiecutter" />
</a>

An end-to-end MLOps project for predictive maintenance on the AI4I 2020 dataset (UCI, S. Matzka, 2020): a reproducible training pipeline, a REST API and an MCP server that exposes the model to AI clients. Course project for SE4AI 2026/27, University of Bari Aldo Moro.

> **Synthetic-data notice.** The dataset is synthetic and most failures follow explicit rules, so good scores prove little about real plants. All numbers below are measured on this dataset only. The data has no time axis, so this is a failure classifier, not an early-warning system.

## Contents

[Architecture](#architecture) · [Quickstart](#quickstart) · [Reproduce](#reproduce-the-pipeline) · [API](#api) · [MCP server](#mcp-server) · [Quality](#quality-assurance) · [Model](#model-development) · [Results](#test-set-results) · [Limitations](#limitations) · [Roadmap](#roadmap) · [Layout](#project-layout)

## Architecture

```mermaid
flowchart LR
    subgraph Training
        D[(AI4I 2020<br>DVC / DagsHub)] --> S[split] --> V[validate] --> T[train] --> C[calibrate_threshold]
        T -. metrics .-> M[(MLflow registry)]
    end
    C --> F[model + threshold.json]
    F --> A[FastAPI service]
    A --> L[(SQLite prediction log)]
    Client[AI client] --> P[MCP server] -->|HTTP| A
```

The MCP server holds no model: it calls the API, so there is a single place where predictions are computed and logged.

| Area | Tools |
|---|---|
| Data and pipeline | DVC, DagsHub, Prefect |
| Modelling | scikit-learn, XGBoost, MLflow |
| Serving | FastAPI, Scalar, SQLite, MCP Python SDK |
| Quality | Ruff, Pytest, Great Expectations, GitHub Actions |

## Quickstart

```bash
git clone https://github.com/LyesArabM/predictive-maintenance-mlops.git
cd predictive-maintenance-mlops
uv venv --python 3.12
```

Activate the environment with `.venv\Scripts\Activate.ps1` (Windows PowerShell), `source .venv/Scripts/activate` (Git Bash) or `source .venv/bin/activate` (Linux/macOS). Then:

```bash
uv pip install -r requirements.txt
dvc remote modify origin --local auth basic
dvc remote modify origin --local user <dagshub-username>
dvc remote modify origin --local password <dagshub-token>
dvc pull
uvicorn api.main:app --reload
```

Open http://127.0.0.1:8000/docs. The DagsHub token stays in `.dvc/config.local`, which is never committed.

## Reproduce the pipeline

```bash
dvc repro
```

| Stage | What it does |
|---|---|
| `split` | Stratified 80/20 train/test split (seed 42) |
| `validate` | Great Expectations checks on both splits |
| `train` | 4 experiments, 5-fold x 3-repeat stratified CV |
| `calibrate_threshold` | Calibrated final model and cost-based threshold |

Parameters are in `params.yaml`.

To log to MLflow and run the promotion gate, create a `.env` file with `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME` and `MLFLOW_TRACKING_PASSWORD`, then run:

```bash
python flows/pipeline.py
```

The flow chains `dvc repro` and the promotion gate. The test-set evaluation is excluded on purpose: it is a one-off step.

## API

```bash
uvicorn api.main:app --reload
```

The interactive reference at `http://127.0.0.1:8000/docs` is powered by Scalar. Swagger UI and ReDoc are disabled.

| Endpoint | Purpose |
|---|---|
| `GET /health` | Confirms the API process is running |
| `GET /ready` | Confirms the model and threshold are loaded, otherwise HTTP 503 |
| `POST /v1/predict` | Scores one reading: probability, flag, risk level, model version, prediction ID |
| `POST /v1/predict/batch` | Scores 1 to 100 readings |
| `GET /v1/model/info` | Model version, alias, threshold assumptions, calibration, training metrics |
| `POST /v1/feedback` | Adds the observed outcome (0 or 1) to a logged prediction |

Example request:

```bash
curl -X POST http://127.0.0.1:8000/v1/predict \
  -H "Content-Type: application/json" \
  -d '{"type":"L","air_temperature_k":300,"process_temperature_k":310,"rotational_speed_rpm":1500,"torque_nm":40,"tool_wear_min":50}'
```

| Input | Unit | Allowed range |
|---|---|---|
| `type` | | L, M, H |
| `air_temperature_k` | K | 290 to 310 |
| `process_temperature_k` | K | 300 to 320 |
| `rotational_speed_rpm` | rpm | 1000 to 3000 |
| `torque_nm` | Nm | 0 to 100 |
| `tool_wear_min` | min | 0 to 300 |

Predictions are logged to `data/predictions.db`, which is local and not committed. Configuration variables: `MODEL_PATH`, `THRESHOLD_PATH`, `PREDICTION_DB`, `METRICS_PATH`, `MODEL_VERSION`, `MODEL_ALIAS`.

The API has no authentication and is intended for local development.

## MCP server

| Tool | Purpose |
|---|---|
| `predict_failure` | Scores one operating reading (same inputs and units as above) |
| `get_model_info` | Returns model version, threshold and training metrics |

Start the API first. To explore the tools with the MCP Inspector (requires Node.js):

```bash
npx @modelcontextprotocol/inspector python -m mcp_server.server
```

| Variable | Default |
|---|---|
| `API_URL` | `http://127.0.0.1:8000` |
| `MCP_HOST` | `127.0.0.1` |
| `MCP_PORT` | `8001` |

## Quality assurance

```bash
uv pip install -r requirements-dev.txt
ruff check .
python -m pytest
```

GitHub Actions runs linting and tests (`.github/workflows/ci.yml`). Data validation runs as the `validate` pipeline stage.

## Deployment and rollback

Pushes to `main` trigger `.github/workflows/deploy.yml`:

1. Pulls the model artifacts from DagsHub (`dvc pull train calibrate_threshold`).
2. Builds and pushes `ghcr.io/lyesarabm/pm-api:<commit-sha>` to GHCR.
3. Calls `.github/workflows/deploy-ec2.yml` to copy `deploy/` to `~/app` on EC2, set `IMAGE_TAG=<commit-sha>`, run `docker compose -f docker-compose.prod.yml pull api mcp` and `up -d api mcp`.
4. Runs smoke tests against `/health`, `/ready` (asserting `model_version == <commit-sha>`), `/v1/predict` (overstrain sanity case expects `flagged: true`), and the MCP `get_model_info` tool over `streamable-http` inside EC2 (port `8001` stays bound to `127.0.0.1`).

Required GitHub Actions secrets: `DAGSHUB_TOKEN`, `EC2_HOST`, `EC2_USER`, `EC2_SSH_KEY`.

### Rollback

1. Open GitHub → **Actions** → **Rollback** → **Run workflow**.
2. Enter a previous commit SHA tag from **Packages** (`pm-api`).
3. Wait for the deploy and smoke-test job to turn green.

HTTPS with a domain and reverse proxy is not configured; the demo uses HTTP on port `8000`.

## Monitoring and retraining

The monitoring stack runs locally with `docker compose -f docker-compose.yml up -d --build` (and on EC2 with `--profile monitoring` in `deploy/docker-compose.prod.yml`, keeping Prometheus port `9090` unpublished).

- **Prometheus metrics (`GET /metrics`)**: `http_requests_total`, `http_request_duration_seconds`, `predictions_total{risk_level}`, `prediction_probability`, `drift_detected` (0/1), and `rolling_recall`.
- **Grafana (`http://127.0.0.1:3000`)**: auto-provisions the Prometheus datasource, the 7-panel dashboard (`deploy/grafana/dashboards/pm-dashboard.json`), and 4 alert rules (`deploy/grafana/provisioning/alerting/alerts.yml`: 5xx > 2%, p95 latency > 250 ms, drift == 1, rolling recall < 0.80). Configure `GF_SMTP_*` environment variables on EC2 to enable email delivery.
- **Load testing (Locust)**:
  ```bash
  locust -f monitoring/locustfile.py --host http://127.0.0.1:8000 --headless -u 50 -r 5 -t 5m --html reports/locust_report.html
  ```
- **Traffic simulator & feedback** *(drift is **injected** synthetically on tool wear, torque, and air temperature — not observed in a real plant)*:
  ```bash
  python monitoring/traffic_simulator.py --count 100 --rate 10 --feedback
  python monitoring/traffic_simulator.py --count 100 --rate 10 --drift
  ```
- **Drift check (`monitoring/check_drift.py`)**: compares `data/processed/train.csv` against the last `N` rows of `data/predictions.db` using `alibi_detect.cd.KSDrift` when installed (otherwise the equivalent `scipy.stats.ks_2samp` + Bonferroni test in `api/monitoring.py`). The API also updates `drift_detected` online against `reports/reference_sample.csv` and updates `rolling_recall` on every `/v1/feedback` call.
- **Retraining flow (`flows/retrain.py`)**: checks drift and, when drift is flagged (or `--force` is passed), runs `dvc repro` and the promotion gate. Test-set evaluation stays excluded.

## Model development

### Model selection (cross-validation on the train set)

| Experiment | PR-AUC (mean ± std) |
|---|---|
| logreg_raw | 0.414 ± 0.047 |
| logreg_derived | 0.431 ± 0.043 |
| xgboost_raw | 0.749 ± 0.043 |
| **xgboost_derived (best)** | **0.864 ± 0.035** |

Derived features (`temp_diff`, `power`, `strain`) add 0.115 PR-AUC for XGBoost. For logistic regression the gain is within fold-to-fold noise (about 0.04).

### Calibration

XGBoost is trained with `scale_pos_weight`, which inflates its probabilities.

| Method | Brier | PR-AUC |
|---|---|---|
| none | 0.0130 ± 0.0021 | 0.8637 |
| **sigmoid (chosen)** | **0.0093 ± 0.0015** | 0.8734 |
| isotonic | 0.0092 ± 0.0016 | 0.8710 |

Sigmoid and isotonic are within one standard deviation of each other, so sigmoid was chosen: it is simpler and less prone to overfitting with about 270 positives.

### Decision threshold

The threshold minimises `ratio x false negatives + false positives` on out-of-fold train predictions.

- The cost ratio of 10 and the minimum recall of 0.80 are **assumptions**.
- Chosen threshold: **0.21**, with out-of-fold recall 0.845.
- Sensitivity (ratio to threshold): 2 → 0.43, 5 → 0.29, 10 → 0.21, 20 → 0.04, 50 → 0.01. The threshold drops sharply above a ratio of 10.
- Risk levels: high from 0.21, medium from 0.105 to below 0.21, low below 0.105.

### Promotion gate

A challenger replaces the champion if its mean cross-validated PR-AUC is higher by at least 0.02 (an assumed margin). Within that margin it wins only if its Brier score is lower and both runs logged one. Version 2 (sigmoid-calibrated) was promoted manually once, because its PR-AUC gain (+0.01) is inside the margin but the threshold and risk levels require calibrated probabilities.

## Test-set results

The test set was used **once**, after the model, calibration and threshold were frozen. It has 2,000 rows and **68 failures** (3.4%). Intervals are 95% bootstrap intervals (1,000 resamples).

| Metric | Value | 95% CI |
|---|---|---|
| PR-AUC | 0.864 | 0.789 to 0.927 |
| Recall | 0.853 | 0.758 to 0.934 |
| Precision | 0.734 | 0.633 to 0.833 |
| F2 | 0.826 | 0.744 to 0.891 |
| Brier | 0.0097 | 0.0062 to 0.0135 |

Confusion matrix at threshold 0.21: TN 1,911, FP 21, FN 10, TP 58.

| Group | Rows | Failures | Recall | Precision |
|---|---|---|---|---|
| Type L | 1,200 | 47 | 0.915 | 0.741 |
| Type M | 600 | 17 | 0.765 | 0.765 |
| Type H | 200 | 4 | 0.500 | 0.500 |
| Wear 0 to 100 min | 953 | 20 | 1.000 | 0.769 |
| Wear 100 to 200 min | 885 | 20 | 0.950 | 0.704 |
| Wear above 200 min | 162 | 28 | 0.679 | 0.731 |

These breakdowns are descriptive only. Type H has too few failures to interpret. Nine of the ten missed failures have more than 200 minutes of tool wear, where the model is clearly weaker (Brier 0.069).

## Limitations

- Synthetic data with mostly rule-based failures: the numbers do not show how the model would behave in a real plant.
- Only 68 test failures, so confidence intervals are wide.
- No time axis or machine history, so no forecasting.
- Weaker performance on heavily worn tools.

## Documentation

- [Model Card](docs/model_card.md)
- [Dataset Card](docs/dataset_card.md)

The dataset is licensed under [CC BY 4.0](https://doi.org/10.24432/C5HS5C).

## Roadmap

- [x] Reproducible pipeline
- [x] Quality checks and CI
- [x] API, MCP server and cards
- [x] Docker, Compose and deployment on AWS
- [x] Monitoring, drift detection and retraining

## Project layout

```
├── api                 <- FastAPI service
├── data                <- Raw and processed data (tracked with DVC)
├── docs                <- Documentation and cards
├── flows/pipeline.py   <- Prefect flow: dvc repro + promotion gate
├── mcp_server          <- MCP server exposing the model
├── models              <- Trained models
├── notebooks           <- Exploration notebooks
├── references          <- Reference material
├── reports             <- Metrics and figures
├── tests               <- Pytest suite
├── predictive_maintenance_mlops
│   ├── features.py     <- Feature engineering
│   └── modeling        <- Training, calibration, threshold, registry, promotion, evaluation
├── dvc.yaml            <- Pipeline stages
├── params.yaml         <- Pipeline parameters
└── requirements.txt    <- Pinned dependencies
```
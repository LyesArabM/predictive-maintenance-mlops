# predictive-maintenance-mlops

<a target="_blank" href="https://cookiecutter-data-science.drivendata.org/">
    <img src="https://img.shields.io/badge/CCDS-Project%20template-328F97?logo=cookiecutter" />
</a>

An end-to-end MLOps project for predictive maintenance on the AI4I 2020 dataset (UCI, S. Matzka, 2020): a reproducible training pipeline, a REST API and an MCP server that exposes the model to AI clients. Course project for SE4AI 2026/27, University of Bari Aldo Moro.

> **Synthetic-data notice.** The dataset is synthetic and most failures follow explicit rules, so good scores prove little about real plants. All numbers below are measured on this dataset only. The data has no time axis, so this is a failure classifier, not an early-warning system.

## Contents

[Status](#project-status) · [Architecture](#architecture) · [Quickstart](#quickstart) · [Reproduce](#reproduce-the-pipeline) · [API](#api) · [MCP server](#mcp-server) · [Quality](#quality-assurance) · [Model](#model-development) · [Results](#test-set-results) · [Monitoring](#monitoring-and-retraining) · [Deployment](#deployment-and-rollback) · [Limitations](#limitations) · [Roadmap](#roadmap) · [Layout](#project-layout)

## Project status

The M6 monitoring implementation and the Locust dependency are merged into `main`. The local checks passed: Ruff, 66 Pytest tests (2 xfailed), the DVC pipeline, and a local Docker Compose monitoring-stack smoke test.

**The M6 release is not yet verified on EC2.** A previous Deploy run failed while pulling model artifacts from DagsHub, before building or deploying the image. Confirm the [Deploy workflow](https://github.com/LyesArabM/predictive-maintenance-mlops/actions/workflows/deploy.yml) is green for the current `main` commit before assuming EC2 is updated. The workflow deploys the API and MCP services; Prometheus and Grafana require the separate `monitoring` Compose profile described below.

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

Use a DagsHub token with access to the repository's DVC artifacts. Keep it private: the commands above save it to `.dvc/config.local`, which must never be committed. GitHub Actions needs the same current token in the repository Actions secret `DAGSHUB_TOKEN`; a local `.env` file is not available to GitHub runners.

Open http://127.0.0.1:8000/docs. The root path `/` is not an API route and returns 404; use `/docs`, `/health`, or `/ready`.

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

For a fresh clone, configure the DagsHub remote credentials and run `dvc pull` before `dvc repro`. The model files and the threshold-sensitivity figure are DVC outputs, not Git files. The DagsHub remote must contain every hash referenced by `dvc.lock`; otherwise `dvc pull` fails and deployment cannot build the image.

If GitHub Actions reports missing DVC cache hashes, verify that those outputs were pushed to the configured DagsHub remote and that the `DAGSHUB_TOKEN` Actions secret has read access. Local DVC credentials do not configure the GitHub runner.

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

The API has no authentication. Do not expose it directly to untrusted networks; the current EC2 demo uses plain HTTP on port `8000`. For real use, restrict network access or put it behind an authenticated HTTPS reverse proxy.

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
python -m pytest -q -rs
```

`requirements-dev.txt` includes the pinned Locust version used for load testing. GitHub Actions runs linting and tests (`.github/workflows/ci.yml`). Data validation runs as the `validate` pipeline stage.

## Deployment and rollback

Pushes to `main` trigger `.github/workflows/deploy.yml`. The workflow:

1. Pulls model artifacts from DagsHub using its S3-compatible DVC remote (`dvc pull -r dagshub-ci train calibrate_threshold`). The `DAGSHUB_TOKEN` repository secret is used as both the S3 access key and secret key. If the pull fails, the image build and EC2 deployment are skipped.
2. Builds and pushes `ghcr.io/lyesarabm/pm-api:<commit-sha>` to GHCR.
3. Calls `.github/workflows/deploy-ec2.yml` to copy `deploy/` to `~/app` on EC2, set `IMAGE_TAG=<commit-sha>`, run `docker compose -f docker-compose.prod.yml pull api mcp` and `up -d api mcp`.
4. Runs smoke tests against `/health`, `/ready` (asserting `model_version == <commit-sha>`), `/v1/predict` (overstrain sanity case expects `flagged: true`), and the MCP `get_model_info` tool over `streamable-http` inside EC2 (port `8001` stays bound to `127.0.0.1`).

Required GitHub Actions secrets: `DAGSHUB_TOKEN`, `EC2_HOST`, `EC2_USER`, `EC2_SSH_KEY`.

The deploy workflow currently starts **only** the API and MCP services. It copies the production Compose and monitoring configuration to EC2, but does not start Prometheus or Grafana. Start those separately after a successful API deployment:

```bash
cd ~/app
export IMAGE_TAG=<full-commit-sha-of-the-deployed-image>
read -s -p "Grafana admin password: " GRAFANA_PASSWORD; echo
export GRAFANA_PASSWORD
docker compose -f docker-compose.prod.yml --profile monitoring up -d
docker compose -f docker-compose.prod.yml --profile monitoring ps
```

Verify on EC2 with `curl -fsS http://127.0.0.1:8000/health`, `curl -fsS http://127.0.0.1:8000/ready`, and `curl -fsS http://127.0.0.1:3000/api/health`. Grafana is available at `http://<EC2-public-IP>:3000` only if the EC2 security group allows port `3000` from your own IP. Do not open Prometheus port `9090`; it is not published by the production Compose file. The API serves `/metrics` on port `8000`, the same port as the public API, so anyone who can reach that API port can also request `/metrics`.

### Rollback

1. Open GitHub → **Actions** → **Rollback** → **Run workflow**.
2. Enter a previous commit SHA tag from **Packages** (`pm-api`).
3. Wait for the deploy and smoke-test job to turn green.

HTTPS with a domain and reverse proxy is not configured; the demo uses HTTP on port `8000`.

## Monitoring and retraining

### Run the local monitoring stack

Install the development tools (including Locust), then start the API, MCP, Prometheus, and Grafana:

```bash
uv pip install -r requirements-dev.txt
# Restore DVC-managed model artifacts first if they are not already present.
dvc pull
docker compose -f docker-compose.yml up -d --build
docker compose -f docker-compose.yml ps
```

Local URLs: API docs at `http://127.0.0.1:8000/docs`, Prometheus at `http://127.0.0.1:9090`, and Grafana at `http://127.0.0.1:3000`. Both monitoring UIs are bound to loopback in local Compose. The local Grafana login is `admin` / `admin` by default; set `GRAFANA_PASSWORD` to override the password.

Check `http://127.0.0.1:9090/api/v1/targets` and confirm the API target is `up`. Grafana provisions a Prometheus datasource, dashboard, and four alert rules from files.

- **Prometheus metrics (`GET /metrics`)**: `http_requests_total`, `http_request_duration_seconds`, `predictions_total{risk_level}`, `prediction_probability`, `drift_detected` (0/1), and `rolling_recall`.
- **Grafana (`http://127.0.0.1:3000`)**: the dashboard is in `deploy/grafana/dashboards/pm-dashboard.json`; alert rules are in `deploy/grafana/provisioning/alerting/alerts.yml` (5xx > 2%, p95 latency > 250 ms, drift == 1, rolling recall < 0.80). The rules are provisioned, but alert delivery still needs a Grafana contact point/notification policy. Configure `GF_SMTP_*` and the contact point to enable email alerts; test each rule deliberately.
- **Load testing (Locust)**:

  If you are not already running the API through Docker Compose, start it in one terminal:

  ```bash
  uvicorn api.main:app --host 127.0.0.1 --port 8000
  ```

  With the Compose stack running, the API is already available on port `8000`; do not start a second copy. Run Locust in another terminal. This uses 50 simulated users for five minutes and saves an HTML report:

  ```bash
  locust -f monitoring/locustfile.py --host http://127.0.0.1:8000 --headless -u 50 -r 5 -t 5m --html reports/locust_report.html
  ```

  The report is generated locally at `reports/locust_report.html`; it is not auto-committed. Record the observed p95 and justify the alert/latency target from the measurement; the target currently configured in Grafana is 250 ms.
- **Traffic simulator & feedback** *(drift is **injected** synthetically on tool wear, torque, and air temperature—not observed in a real plant)*:

  ```bash
  python monitoring/traffic_simulator.py --count 100 --rate 10 --feedback
  python monitoring/traffic_simulator.py --count 100 --rate 10 --drift
  ```
- **Drift check (`monitoring/check_drift.py`)**: compares `data/processed/train.csv` against recent inputs in `data/predictions.db`. It uses `alibi_detect.cd.KSDrift` if Alibi Detect is installed; otherwise it uses the SciPy KS test with Bonferroni correction. The API also updates `drift_detected` online against `reports/reference_sample.csv` and updates `rolling_recall` after `/v1/feedback`.
- **Retraining flow (`flows/retrain.py`)**: checks drift and, when drift is flagged (or `--force` is passed), reruns the existing DVC pipeline and promotion gate. It does not currently turn the production prediction log into a new training snapshot. Test-set evaluation stays excluded.

To stop local services:

```bash
docker compose -f docker-compose.yml down
```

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
- [x] Docker, Compose, and EC2 deployment automation
- [x] Monitoring implementation and local Prometheus/Grafana validation
- [ ] Successful M6 image build and smoke-tested deployment on EC2
- [ ] Start and verify the Prometheus/Grafana profile on EC2
- [ ] Run Locust and retain its measured HTML report
- [ ] Test all four Grafana alerts and configure email contact-point delivery
- [ ] Better Uptime monitor and outage test
- [ ] ML Canvas iteration 2, slides, recorded demo, and timed rehearsal

## Project layout

```
├── api                 <- FastAPI service
├── data                <- Raw and processed data (tracked with DVC)
├── docs                <- Documentation and cards
├── deploy              <- Production Compose, Prometheus, Grafana dashboard and provisioning
├── flows/pipeline.py   <- Prefect flow: dvc repro + promotion gate
├── flows/retrain.py    <- Drift-triggered retraining flow
├── mcp_server          <- MCP server exposing the model
├── models              <- Trained models
├── monitoring          <- Locust, traffic simulation, and drift check scripts
├── notebooks           <- Exploration notebooks
├── references          <- Reference material
├── reports             <- Metrics and figures
├── tests               <- Pytest suite
├── predictive_maintenance_mlops
│   ├── features.py     <- Feature engineering
│   └── modeling        <- Training, calibration, threshold, registry, promotion, evaluation
├── dvc.yaml            <- Pipeline stages
├── params.yaml         <- Pipeline parameters
├── requirements.txt    <- Runtime and pipeline dependencies
└── requirements-dev.txt <- Test, lint, and Locust dependencies
```

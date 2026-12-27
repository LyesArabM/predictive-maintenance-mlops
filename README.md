# Predictive Maintenance MLOps

An end-to-end machine-learning project for predicting equipment failures from
operating measurements. It uses the AI4I 2020 predictive-maintenance dataset
(S. Matzka, 2020) and demonstrates a reproducible ML pipeline, model serving,
monitoring, and integration with AI clients.

> **Scope:** AI4I 2020 is synthetic data, and many failures follow explicit
> rules. The results describe performance on this dataset only; they do not
> demonstrate performance in a real factory. The dataset has no time axis, so
> this project classifies failure risk for a measurement rather than forecasting
> future failures.

## Project overview

The project takes machine operating measurements through a data pipeline,
trains and evaluates candidate classifiers, and serves predictions through a
REST API. An MCP server provides an AI-client interface to that same API.
Predictions and subsequent outcome feedback are recorded so the service can
report operational metrics and check for changes in the input data.

```mermaid
flowchart LR
    D[(AI4I 2020<br>DVC / DagsHub)] --> S[Split and validate]
    S --> T[Train and compare models]
    T --> C[Calibrate and select threshold]
    C --> F[Model artifacts]
    F --> A[FastAPI]
    A --> L[(SQLite prediction log)]
    Client[AI client] --> M[MCP server]
    M -->|HTTP| A
    A --> P[Prometheus metrics]
    P --> G[Grafana dashboards and alerts]
```

The MCP server does not load a separate model. It calls the REST API, keeping
prediction behavior and logging in one service.

## Data and training pipeline

The DVC pipeline prepares a stratified 80/20 train/test split, validates the
data with Great Expectations, compares model experiments, and calibrates the
selected model and its decision threshold. Pipeline parameters are defined in
[`params.yaml`](params.yaml), and stages are defined in [`dvc.yaml`](dvc.yaml).

Model selection uses repeated stratified cross-validation on the training data.
Experiments compare logistic regression and XGBoost, with and without derived
features (`temp_diff`, `power`, and `strain`). The selected XGBoost model uses
the derived features and sigmoid probability calibration. A cost-based
threshold is selected using out-of-fold predictions; the configured false
negative cost ratio and minimum recall are assumptions, not measured plant
costs.

The training pipeline and model artifacts are managed with DVC and DagsHub.
MLflow is used to log experiments and support the model promotion gate. The
Prefect flow in [`flows/pipeline.py`](flows/pipeline.py) coordinates pipeline
execution and promotion.

## Model evaluation

The model, calibration method, and decision threshold were selected before the
test set was evaluated. The test set contains 2,000 measurements, including 68
failures. The following results are specific to this split:

| Metric | Result | 95% bootstrap interval |
|---|---:|---:|
| PR-AUC | 0.864 | 0.789–0.927 |
| Recall | 0.853 | 0.758–0.934 |
| Precision | 0.734 | 0.633–0.833 |
| F2 | 0.826 | 0.744–0.891 |
| Brier score | 0.0097 | 0.0062–0.0135 |

At the selected threshold of 0.21, the test-set confusion matrix is TN 1,911,
FP 21, FN 10, TP 58. Results are less reliable for small groups: for example,
the Type H subset contains only four failures. Performance is also weaker for
measurements with more than 200 minutes of tool wear.

## Prediction services

### REST API

The FastAPI service scores individual or batched measurements and exposes
health, readiness, model information, and feedback endpoints.

| Endpoint | Purpose |
|---|---|
| `GET /health` | Reports whether the API process is running |
| `GET /ready` | Reports whether the model and threshold are loaded |
| `POST /v1/predict` | Predicts failure probability and risk for one measurement |
| `POST /v1/predict/batch` | Predicts for a batch of 1–100 measurements |
| `GET /v1/model/info` | Returns model version, threshold, and training metrics |
| `POST /v1/feedback` | Records the observed outcome for a logged prediction |

Inputs include machine type, air and process temperatures, rotational speed,
torque, and tool wear. Predictions are stored in a local SQLite database.

### MCP server

The MCP server exposes `predict_failure` and `get_model_info` tools for
compatible AI clients. It forwards requests to the REST API rather than
performing inference itself.

## Monitoring and retraining

The monitoring stack uses Prometheus and Grafana. The API publishes metrics for
HTTP requests, prediction risk levels, drift, and rolling recall. Grafana
provisions a dashboard and alert rules for elevated server errors, latency,
drift, and low rolling recall.

The project also includes a Locust load-test scenario, a traffic simulator,
and a drift-checking script. Drift checks compare training data with recent
prediction inputs. Synthetic traffic can be used to exercise the monitoring
features; injected drift is simulated and is not evidence of real-world drift.

The retraining flow in [`flows/retrain.py`](flows/retrain.py) can rerun the
existing DVC pipeline when drift is detected or when explicitly forced. It does
not currently create a new training dataset from the production prediction
log.

## Deployment

GitHub Actions workflows build and publish the API image and deploy the API and
MCP services to EC2. Deployment smoke checks cover service health, readiness,
a prediction, and MCP model information. Prometheus and Grafana are configured
as a separate Docker Compose monitoring profile.

The current demonstration uses HTTP. The API does not provide authentication,
so it should not be exposed to untrusted networks without suitable network
restrictions or an authenticated HTTPS proxy.

## Project structure

```text
api/                         FastAPI prediction service
data/                        Raw and processed data (DVC-managed)
deploy/                      Docker Compose and monitoring configuration
docs/                        Dataset and model documentation
flows/                       Pipeline and retraining flows
mcp_server/                  MCP tools for AI clients
monitoring/                  Drift, traffic simulation, and load testing
predictive_maintenance_mlops/ Feature engineering and model development
tests/                       Automated tests
dvc.yaml                     DVC pipeline stages
params.yaml                  Pipeline and model parameters
```

## Documentation

- [Model card](docs/model_card.md)
- [Dataset card](docs/dataset_card.md)

The dataset is licensed under [CC BY 4.0](https://doi.org/10.24432/C5HS5C).

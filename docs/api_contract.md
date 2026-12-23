# API contract

Base URL (local): `http://127.0.0.1:8000`. All request and response bodies are JSON.

| Method | Path | Purpose | Errors |
|---|---|---|---|
| GET | `/health` | Liveness; does not depend on the model | None |
| GET | `/ready` | Confirms the model and threshold are loaded | 503 |
| POST | `/v1/predict` | One reading in, one prediction out | 422 invalid input, 503 model unavailable |
| POST | `/v1/predict/batch` | Scores 1 to 100 readings in one request | 422 empty, oversized, or invalid batch; 503 model unavailable |
| GET | `/v1/model/info` | Reports model version, alias, threshold assumptions, calibration, and training metrics | 503 model unavailable |
| POST | `/v1/feedback` | Sets the observed outcome for a logged prediction | 404 unknown ID, 422 invalid body, 503 prediction log unavailable |

## Reading

Each reading has six raw inputs:

| Field | Type | Range |
|---|---|---|
| `type` | `L`, `M`, or `H` | |
| `air_temperature_k` | number | 290 to 310 |
| `process_temperature_k` | number | 300 to 320 |
| `rotational_speed_rpm` | number | 1000 to 3000 |
| `torque_nm` | number | 0 to 100 |
| `tool_wear_min` | number | 0 to 300 |

Derived features (temperature difference, power, and strain) are computed inside
the saved pipeline.

## Prediction

The response contains `prediction_id`, `failure_probability` (0 to 1), `flagged`,
`risk_level`, `threshold`, and `model_version`. `flagged` is true when the
probability is at or above the threshold. Risk is `high` at or above the
threshold, `medium` from half the threshold to below the threshold, and `low`
below half the threshold.

## Batch prediction

The request body is `{"readings": [...]}` with between 1 and 100 valid readings.
The response contains one prediction per reading, in request order. Each reading
is logged separately.

## Model information

`GET /v1/model/info` reports the active threshold and the `cost_ratio`,
`recall_target`, and `calibration` values from the threshold configuration.
`model_version` and `alias` come from `MODEL_VERSION` and `MODEL_ALIAS`, which
both default to `local`. `training_metrics` contains cross-validation scores
from the training set only, when the metrics file is available.

The current threshold (0.21) reflects assumptions of cost ratio 10 and recall
target 0.80; these are not measured operational requirements.

## Feedback

The request body is `{"prediction_id": "...", "label": 0}` or
`{"prediction_id": "...", "label": 1}`. Label 1 means the machine failed and
label 0 means it did not fail. The ID must refer to an existing prediction log
entry.

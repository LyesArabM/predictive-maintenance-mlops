from typing import Literal

from pydantic import BaseModel, Field

MAX_BATCH = 100

# API field name -> column name that the trained pipeline expects.
MODEL_COLUMNS = {
    "type": "Type",
    "air_temperature_k": "Air temperature [K]",
    "process_temperature_k": "Process temperature [K]",
    "rotational_speed_rpm": "Rotational speed [rpm]",
    "torque_nm": "Torque [Nm]",
    "tool_wear_min": "Tool wear [min]",
}


# One machine operating reading: the six raw inputs.
# The derived features (temperature difference, power, strain) are computed
# inside the saved pipeline, so the API never receives them.
# Ranges = observed range in train plus a margin (EDA table).
# Keep them in sync with the ranges in validate_data.py.
class Reading(BaseModel):
    type: Literal["L", "M", "H"] = Field(description="Product quality variant")
    air_temperature_k: float = Field(ge=290, le=310, description="Air temperature, kelvin")
    process_temperature_k: float = Field(
        ge=300, le=320, description="Process temperature, kelvin"
    )
    rotational_speed_rpm: float = Field(
        ge=1000, le=3000, description="Rotational speed, rpm"
    )
    torque_nm: float = Field(ge=0, le=100, description="Torque, newton-metres")
    tool_wear_min: float = Field(ge=0, le=300, description="Tool wear, minutes")


# Response of /v1/predict.
# flagged = probability at or above the threshold.
# risk_level: high at or above the threshold, medium from half the threshold, low below.
class Prediction(BaseModel):
    prediction_id: str
    failure_probability: float = Field(ge=0, le=1)
    flagged: bool
    risk_level: Literal["low", "medium", "high"]
    threshold: float
    model_version: str


# Body of /v1/predict/batch: between 1 and MAX_BATCH readings.
class BatchRequest(BaseModel):
    readings: list[Reading] = Field(min_length=1, max_length=MAX_BATCH)


class BatchResponse(BaseModel):
    predictions: list[Prediction]


# Body of /v1/feedback: the observed outcome of an earlier prediction.
class Feedback(BaseModel):
    prediction_id: str
    label: int = Field(ge=0, le=1, description="Observed outcome: 1 = failed, 0 = did not fail")


class FeedbackResult(BaseModel):
    prediction_id: str
    label: int


# The cost ratio and recall target are assumptions, not measured values.
class ModelInfo(BaseModel):
    model_version: str
    alias: str
    threshold: float
    cost_ratio: float | None = None
    recall_target: float | None = None
    calibration: str | None = None
    training_metrics: dict | None = Field(
        default=None, description="Cross-validation scores on the training set only"
    )
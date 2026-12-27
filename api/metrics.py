from prometheus_client import Counter, Gauge, Histogram

REQUESTS_TOTAL = Counter(
    "http_requests_total",
    "Total HTTP requests handled by the API",
    ["method", "path", "status"],
)

REQUEST_LATENCY_SECONDS = Histogram(
    "http_request_duration_seconds",
    "HTTP request latency in seconds",
    ["method", "path"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)

PREDICTIONS_TOTAL = Counter(
    "predictions_total",
    "Total predictions served by risk level",
    ["risk_level"],
)

PREDICTION_PROBABILITY = Histogram(
    "prediction_probability",
    "Distribution of predicted failure probabilities",
    buckets=(0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
)

# Filled by S6.6 (Alibi Detect) and S6.7 (outcome monitoring).
DRIFT_DETECTED = Gauge(
    "drift_detected",
    "1 when input data drift is detected, else 0",
)

ROLLING_RECALL = Gauge(
    "rolling_recall",
    "Rolling recall computed from labeled rows in the prediction log",
)

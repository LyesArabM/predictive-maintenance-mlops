import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

# One row per prediction. These column names are used by the monitoring in M6,
# so keep them stable. label stays NULL until /v1/feedback fills it.
SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    prediction_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    type TEXT NOT NULL,
    air_temperature_k REAL NOT NULL,
    process_temperature_k REAL NOT NULL,
    rotational_speed_rpm REAL NOT NULL,
    torque_nm REAL NOT NULL,
    tool_wear_min REAL NOT NULL,
    failure_probability REAL NOT NULL,
    flagged INTEGER NOT NULL,
    risk_level TEXT NOT NULL,
    threshold REAL NOT NULL,
    model_version TEXT NOT NULL,
    latency_ms REAL NOT NULL,
    label INTEGER
)
"""

INSERT = """
INSERT INTO predictions (
    prediction_id, created_at, type, air_temperature_k, process_temperature_k,
    rotational_speed_rpm, torque_nm, tool_wear_min, failure_probability,
    flagged, risk_level, threshold, model_version, latency_ms
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""


# A new connection for each call: endpoints run in a thread pool, and a
# SQLite connection should not be shared between threads.
def _connect(path):
    return closing(sqlite3.connect(path, timeout=10))


def init_db(path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _connect(path) as con, con:  # the second "con" commits on success
        con.execute(SCHEMA)


# readings and predictions are two lists of the same length, in the same order.
def log_predictions(path, readings, predictions, latency_ms: float) -> None:
    now = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
    rows = []
    for r, p in zip(readings, predictions, strict=True):
        rows.append(
            (
                p.prediction_id,
                now,
                r.type,
                r.air_temperature_k,
                r.process_temperature_k,
                r.rotational_speed_rpm,
                r.torque_nm,
                r.tool_wear_min,
                p.failure_probability,
                int(p.flagged),
                p.risk_level,
                p.threshold,
                p.model_version,
                latency_ms,
            )
        )
    with _connect(path) as con, con:
        con.executemany(INSERT, rows)


# Used by /v1/feedback. Returns False when the prediction id is unknown.
def set_label(path, prediction_id: str, label: int) -> bool:
    with _connect(path) as con, con:
        cursor = con.execute(
            "UPDATE predictions SET label = ? WHERE prediction_id = ?",
            (label, prediction_id),
        )
        return cursor.rowcount > 0


def read_rows(path, limit: int | None = None) -> list[dict]:
    query = "SELECT * FROM predictions ORDER BY created_at"
    if limit is not None:
        query += f" LIMIT {int(limit)}"
    with _connect(path) as con:
        con.row_factory = sqlite3.Row
        return [dict(row) for row in con.execute(query)]
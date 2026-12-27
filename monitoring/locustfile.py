"""Locust load test for POST /v1/predict (roadmap S6.4).

Run headless (50 users, 5 minutes, HTML report):
    locust -f monitoring/locustfile.py --host http://127.0.0.1:8000 \
        --headless -u 50 -r 5 -t 5m --html reports/locust_report.html
"""

from pathlib import Path
import random

from locust import HttpUser, between, task
import pandas as pd

TEST_CSV = Path(__file__).resolve().parents[1] / "data" / "processed" / "test.csv"

COLUMN_MAP = {
    "Type": "type",
    "Air temperature [K]": "air_temperature_k",
    "Process temperature [K]": "process_temperature_k",
    "Rotational speed [rpm]": "rotational_speed_rpm",
    "Torque [Nm]": "torque_nm",
    "Tool wear [min]": "tool_wear_min",
}


def load_readings() -> list[dict]:
    df = pd.read_csv(TEST_CSV, usecols=list(COLUMN_MAP.keys())).rename(columns=COLUMN_MAP)
    return df.to_dict(orient="records")


READINGS = load_readings()


class MaintenanceUser(HttpUser):
    wait_time = between(0.2, 1.0)

    @task
    def predict(self) -> None:
        self.client.post("/v1/predict", json=random.choice(READINGS))

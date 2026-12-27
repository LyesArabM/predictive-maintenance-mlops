"""Replay held-out readings against the API with optional injected drift & feedback (S6.5).

Drift is INJECTED (synthetic shift on tool_wear_min and torque_nm), never claimed as observed.

Examples:
    # Normal traffic + true labels sent to /v1/feedback
    python monitoring/traffic_simulator.py --count 100 --rate 10 --feedback

    # Injected drift traffic
    python monitoring/traffic_simulator.py --count 100 --rate 10 --drift
"""

import argparse
from pathlib import Path
import random
import time

import httpx
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data" / "processed" / "test.csv"

COLUMN_MAP = {
    "Type": "type",
    "Air temperature [K]": "air_temperature_k",
    "Process temperature [K]": "process_temperature_k",
    "Rotational speed [rpm]": "rotational_speed_rpm",
    "Torque [Nm]": "torque_nm",
    "Tool wear [min]": "tool_wear_min",
}


def build_payload(row: dict, drift: bool = False) -> dict:
    """Convert one CSV row to a valid API payload, optionally injecting drift."""
    payload = {api_key: row[csv_key] for csv_key, api_key in COLUMN_MAP.items()}
    if drift:
        payload["tool_wear_min"] = min(300.0, float(payload["tool_wear_min"]) + 80.0)
        payload["torque_nm"] = min(100.0, float(payload["torque_nm"]) + 15.0)
        payload["air_temperature_k"] = min(310.0, float(payload["air_temperature_k"]) + 2.5)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay held-out rows against /v1/predict.")
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="API base URL")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="CSV file to replay")
    parser.add_argument("--count", type=int, default=100, help="Number of readings to send")
    parser.add_argument("--rate", type=float, default=10.0, help="Requests per second")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for row sampling")
    parser.add_argument("--drift", action="store_true", help="Inject synthetic feature drift")
    parser.add_argument(
        "--feedback",
        action="store_true",
        help="Send true Machine failure labels to /v1/feedback after predictions",
    )
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    rng = random.Random(args.seed)
    indices = [rng.randrange(len(df)) for _ in range(args.count)]
    interval = 1.0 / max(args.rate, 0.1)

    flagged = 0
    feedback_sent = 0
    pending_feedback: list[tuple[str, int]] = []
    mode = "INJECTED DRIFT" if args.drift else "NORMAL"
    print(f"Sending {args.count} {mode} readings to {args.url} at ~{args.rate} req/s...")

    with httpx.Client(base_url=args.url, timeout=10.0) as client:
        for idx in indices:
            row = df.iloc[idx].to_dict()
            payload = build_payload(row, drift=args.drift)
            resp = client.post("/v1/predict", json=payload)
            resp.raise_for_status()
            body = resp.json()
            if body["flagged"]:
                flagged += 1
            if args.feedback and "Machine failure" in row:
                pending_feedback.append((body["prediction_id"], int(row["Machine failure"])))
            time.sleep(interval)

        for prediction_id, label in pending_feedback:
            fb = client.post(
                "/v1/feedback",
                json={"prediction_id": prediction_id, "label": label},
            )
            fb.raise_for_status()
            feedback_sent += 1

    print(
        f"Done ({mode}): sent={args.count}, flagged={flagged} ({100 * flagged / args.count:.1f}%),"
        f" feedback_sent={feedback_sent}"
    )


if __name__ == "__main__":
    main()

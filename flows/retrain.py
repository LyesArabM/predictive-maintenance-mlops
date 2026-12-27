"""Drift-triggered retraining flow (roadmap S6.10).

Runs manually or after a drift alert:
    python flows/retrain.py          # retrains only when drift_report.json flags drift
    python flows/retrain.py --force  # retrains immediately

The held-out test-set evaluation is intentionally excluded: it stays a one-off step.
"""

import argparse
import json
from pathlib import Path
import sqlite3
import subprocess
import sys

from dotenv import load_dotenv
from prefect import flow, task

load_dotenv()

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "predictions.db"
DRIFT_REPORT = ROOT / "reports" / "drift_report.json"


@task
def check_drift(window: int = 200) -> dict:
    subprocess.run(
        [sys.executable, "monitoring/check_drift.py", "--window", str(window)],
        check=True,
        cwd=ROOT,
    )
    return json.loads(DRIFT_REPORT.read_text(encoding="utf-8"))


@task
def summarize_prediction_log() -> dict:
    if not DB_PATH.exists():
        return {"total": 0, "labeled": 0}
    with sqlite3.connect(DB_PATH, timeout=10) as con:
        total = con.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        labeled = con.execute(
            "SELECT COUNT(*) FROM predictions WHERE label IS NOT NULL"
        ).fetchone()[0]
    return {"total": int(total), "labeled": int(labeled)}


@task
def run_dvc_repro() -> str:
    result = subprocess.run(
        [sys.executable, "-m", "dvc", "repro"],
        check=True,
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    return result.stdout.strip()[-600:] or "pipeline already up to date"


@task
def run_promotion_gate() -> str:
    result = subprocess.run(
        [sys.executable, "predictive_maintenance_mlops/modeling/promote.py"],
        check=True,
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    return result.stdout.strip()


@flow(name="drift-triggered-retraining", log_prints=True)
def retrain(force: bool = False, window: int = 200) -> None:
    report = check_drift(window=window)
    is_drift = bool(report.get("is_drift"))
    print(f"DRIFT ({report.get('backend')}): is_drift={is_drift}, n_recent={report.get('n_recent')}")

    if not is_drift and not force:
        print("No drift detected and --force not set: skipping retraining.")
        return

    log_stats = summarize_prediction_log()
    print(f"SNAPSHOT: logged={log_stats['total']}, labeled={log_stats['labeled']}")
    print("DVC:", run_dvc_repro())
    print("GATE:", run_promotion_gate())
    print("REDEPLOY: push to main (or trigger Deploy workflow) if a new champion was promoted.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run drift-triggered Prefect retraining flow.")
    parser.add_argument("--force", action="store_true", help="Retrain even without drift")
    parser.add_argument("--window", type=int, default=200, help="Recent SQLite rows for drift")
    args = parser.parse_args()
    retrain(force=args.force, window=args.window)

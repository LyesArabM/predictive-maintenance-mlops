import subprocess
import sys

from dotenv import load_dotenv
from prefect import flow, task

load_dotenv()


@task
def run_dvc_repro() -> str:
    r = subprocess.run(
        [sys.executable, "-m", "dvc", "repro"], check=True, capture_output=True, text=True
    )
    return r.stdout.strip()[-600:] or "pipeline already up to date"


@task
def run_promotion_gate() -> str:
    r = subprocess.run(
        [sys.executable, "predictive_maintenance_mlops/modeling/promote.py"],
        check=True,
        capture_output=True,
        text=True,
    )
    return r.stdout.strip()


@flow(name="retrain-pipeline", log_prints=True)
def pipeline():
    print("DVC:", run_dvc_repro())
    print("GATE:", run_promotion_gate())


if __name__ == "__main__":
    pipeline()

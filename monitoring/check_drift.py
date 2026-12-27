"""Run drift detection on the numeric logged inputs vs training reference (roadmap S6.6).

Uses `alibi_detect.cd.KSDrift` when `alibi-detect` is installed, and otherwise falls back
explicitly to `api.monitoring.compute_ks_drift` (identical two-sample KS + Bonferroni test).
"""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from api import monitoring  # noqa: E402

DEFAULT_REFERENCE = ROOT / "data" / "processed" / "train.csv"
DEFAULT_DB = ROOT / "data" / "predictions.db"
DEFAULT_REPORT = ROOT / "reports" / "drift_report.json"


def run_drift_check(
    reference_path: Path,
    db_path: Path,
    window: int = 200,
    p_val: float = 0.05,
) -> dict:
    reference, feature_names = monitoring.load_reference_matrix(reference_path)
    recent = monitoring.load_recent_matrix(db_path, window=window)
    if len(recent) == 0:
        return {
            "backend": "none",
            "is_drift": 0,
            "n_reference": len(reference),
            "n_recent": 0,
            "p_val_threshold": p_val / len(feature_names),
            "per_feature": {},
        }

    try:
        from alibi_detect.cd import KSDrift

        detector = KSDrift(reference, p_val=p_val, correction="bonferroni")
        preds = detector.predict(recent, drift_type="batch")
        data = preds["data"]
        per_feature = {
            name: {
                "statistic": round(float(data["distance"][i]), 5),
                "p_value": float(data["p_val"][i]),
                "is_drift": bool(data["p_val"][i] < data["threshold"]),
            }
            for i, name in enumerate(feature_names)
        }
        return {
            "backend": "alibi-detect-ks",
            "is_drift": int(data["is_drift"]),
            "n_reference": len(reference),
            "n_recent": len(recent),
            "p_val_threshold": float(data["threshold"]),
            "per_feature": per_feature,
        }
    except ImportError:
        return monitoring.compute_ks_drift(reference, recent, feature_names, p_val=p_val)


def main() -> None:
    parser = argparse.ArgumentParser(description="Check numeric input drift from SQLite log.")
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--window", type=int, default=200)
    parser.add_argument("--p-val", type=float, default=0.05)
    parser.add_argument("--out", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()

    report = run_drift_check(args.reference, args.db, window=args.window, p_val=args.p_val)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

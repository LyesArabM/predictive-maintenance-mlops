import json
from pathlib import Path
import sys

import pandas as pd
from pandera.errors import SchemaErrors
import yaml

try:
    import pandera.pandas as pa
except ImportError:  # older pandera releases
    import pandera as pa

FLAGS = ["TWF", "HDF", "PWF", "OSF", "RNF"]


def build_schema(check_rate: bool = True):
    """Schema of train.csv and test.csv. Ranges match the API table (S4.1)."""
    columns = {
        "UDI": pa.Column(int, pa.Check.in_range(1, 10000), unique=True),
        "Product ID": pa.Column(str, pa.Check.str_matches(r"^[LMH]\d+$"), coerce=True),
        "Type": pa.Column(str, pa.Check.isin(["L", "M", "H"]), coerce=True),
        "Air temperature [K]": pa.Column(float, pa.Check.in_range(290, 310)),
        "Process temperature [K]": pa.Column(float, pa.Check.in_range(300, 320)),
        "Rotational speed [rpm]": pa.Column(int, pa.Check.in_range(1000, 3000)),
        "Torque [Nm]": pa.Column(float, pa.Check.in_range(0, 100)),
        "Tool wear [min]": pa.Column(int, pa.Check.in_range(0, 300)),
        "Machine failure": pa.Column(int, pa.Check.isin([0, 1])),
    }
    for flag in FLAGS:
        columns[flag] = pa.Column(int, pa.Check.isin([0, 1]))

    checks = []
    if check_rate:
        # sanity range around the expected rate of about 3.4 percent
        checks.append(
            pa.Check(
                lambda df: 0.02 < df["Machine failure"].mean() < 0.05,
                error="failure rate outside 2-5 percent",
            )
        )
    # strict=True rejects any column that is not declared
    return pa.DataFrameSchema(columns, strict=True, checks=checks)


def main() -> None:
    with open("params.yaml") as f:
        params = yaml.safe_load(f)["split"]
    schema = build_schema()
    report, ok = {}, True

    for name in ("train_path", "test_path"):
        path = Path(params[name])
        df = pd.read_csv(path)
        try:
            schema.validate(df, lazy=True)  # lazy: report every failure at once
            report[path.name] = {"rows": len(df), "valid": True}
            print(f"{path}: OK ({len(df)} rows)")
        except SchemaErrors as err:
            ok = False
            print(f"{path}: validation FAILED")
            print(err.failure_cases.to_string())
            report[path.name] = {
                "rows": len(df),
                "valid": False,
                "failures": len(err.failure_cases),
            }

    Path("reports").mkdir(exist_ok=True)
    with open("reports/validation.json", "w") as f:
        json.dump(report, f, indent=2)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

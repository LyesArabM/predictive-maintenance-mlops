import json
from pathlib import Path
import sys

import great_expectations as gx
import pandas as pd
import yaml

FLAGS = ["TWF", "HDF", "PWF", "OSF", "RNF"]
EXPECTED_COLUMNS = [
    "UDI",
    "Product ID",
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Machine failure",
    *FLAGS,
]
EXPECTED_TYPES = {
    "UDI": "int64",
    "Product ID": "str",
    "Type": "str",
    "Air temperature [K]": "float64",
    "Process temperature [K]": "float64",
    "Rotational speed [rpm]": "int64",
    "Torque [Nm]": "float64",
    "Tool wear [min]": "int64",
    "Machine failure": "int64",
    **{flag: "int64" for flag in FLAGS},
}


def build_expectation_suite(check_rate: bool = True) -> gx.ExpectationSuite:
    """Build the Great Expectations schema for the train and test splits."""
    suite = gx.ExpectationSuite(name="ai4i_processed_data")
    suite.add_expectation(
        gx.expectations.ExpectTableColumnsToMatchSet(
            column_set=EXPECTED_COLUMNS,
            exact_match=True,
        )
    )

    for column, type_ in EXPECTED_TYPES.items():
        suite.add_expectation(
            gx.expectations.ExpectColumnValuesToBeOfType(column=column, type_=type_)
        )
        suite.add_expectation(gx.expectations.ExpectColumnValuesToNotBeNull(column=column))

    suite.add_expectation(gx.expectations.ExpectColumnValuesToBeUnique(column="UDI"))
    suite.add_expectation(
        gx.expectations.ExpectColumnValuesToMatchRegex(
            column="Product ID",
            regex=r"^[LMH]\d+$",
        )
    )
    suite.add_expectation(
        gx.expectations.ExpectColumnValuesToBeInSet(column="Type", value_set=["L", "M", "H"])
    )
    for column, minimum, maximum in (
        ("UDI", 1, 10000),
        ("Air temperature [K]", 290, 310),
        ("Process temperature [K]", 300, 320),
        ("Rotational speed [rpm]", 1000, 3000),
        ("Torque [Nm]", 0, 100),
        ("Tool wear [min]", 0, 300),
        ("Machine failure", 0, 1),
        *((flag, 0, 1) for flag in FLAGS),
    ):
        suite.add_expectation(
            gx.expectations.ExpectColumnValuesToBeBetween(
                column=column,
                min_value=minimum,
                max_value=maximum,
            )
        )

    if check_rate:
        suite.add_expectation(
            gx.expectations.ExpectColumnMeanToBeBetween(
                column="Machine failure",
                min_value=0.02,
                max_value=0.05,
                strict_min=True,
                strict_max=True,
            )
        )
    return suite


def validate_dataframe(df: pd.DataFrame, check_rate: bool = True) -> dict:
    """Validate a dataframe in an ephemeral Great Expectations context."""
    context = gx.get_context(mode="ephemeral")
    data_source = context.data_sources.add_pandas(name="ai4i_validation")
    data_asset = data_source.add_dataframe_asset(name="processed_data")
    batch_definition = data_asset.add_batch_definition_whole_dataframe("all_rows")
    batch = batch_definition.get_batch(batch_parameters={"dataframe": df})
    result = batch.validate(build_expectation_suite(check_rate=check_rate)).to_json_dict()
    failed_expectations = [
        item.get("expectation_config", {}).get("type", "unknown")
        for item in result.get("results", [])
        if not item.get("success", False)
    ]
    return {
        "valid": bool(result["success"]),
        "failures": failed_expectations,
    }


def main() -> None:
    with open("params.yaml") as f:
        params = yaml.safe_load(f)["split"]
    report, ok = {}, True

    for name in ("train_path", "test_path"):
        path = Path(params[name])
        df = pd.read_csv(path)
        result = validate_dataframe(df)
        report[path.name] = {
            "rows": len(df),
            "valid": result["valid"],
            "failures": result["failures"],
        }
        if result["valid"]:
            print(f"{path}: OK ({len(df)} rows)")
        else:
            ok = False
            print(f"{path}: validation FAILED")
            for failure in result["failures"]:
                print(f"  - {failure}")

    Path("reports").mkdir(exist_ok=True)
    with open("reports/validation.json", "w") as f:
        json.dump(report, f, indent=2)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

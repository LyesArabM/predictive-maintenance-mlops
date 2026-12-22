from importlib import import_module
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import _scorer

# Workaround: Deepchecks asks for the old 'max_error' scorer name
_scorer._SCORERS.setdefault("max_error", _scorer._SCORERS["neg_max_error"])

tabular = import_module("deepchecks.tabular")
suites = import_module("deepchecks.tabular.suites")
Dataset = tabular.Dataset
data_integrity = suites.data_integrity
model_evaluation = suites.model_evaluation
train_test_validation = suites.train_test_validation

FEATURES = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
LABEL = "Machine failure"

REPORT_CSS = """
body {
    box-sizing: border-box;
    max-width: 1200px;
    margin: 24px auto !important;
    padding: 24px !important;
    background: #f3f6fa !important;
    color: #243247;
    font: 16px/1.5 "Segoe UI", Arial, sans-serif;
}
h1, h2, h3 {
    color: #17365d;
}
h1 {
    padding-bottom: 10px;
    border-bottom: 2px solid #d7e1ec;
}
table {
    width: 100%;
    margin: 12px 0 24px;
    border-collapse: collapse;
    background: #fff;
}
th, td {
    padding: 9px 12px;
    border: 1px solid #d7e1ec;
    text-align: left !important;
}
th {
    background: #e8eff7 !important;
}
a {
    color: #1769aa;
}
hr {
    height: 0 !important;
    border: 0;
    border-top: 1px solid #d7e1ec;
    background: transparent !important;
}
"""


def load(path):
    df = pd.read_csv(path)[FEATURES + [LABEL]]
    return Dataset(df, label=LABEL, cat_features=["Type"])


def apply_report_theme(report_path):
    path = Path(report_path)
    html = path.read_text(encoding="utf-8")
    if "</head>" not in html:
        raise ValueError(f"Could not add report theme: {path} has no closing head tag")
    html = html.replace("</head>", f"<style>{REPORT_CSS}</style>\n</head>", 1)
    path.write_text(html, encoding="utf-8")


train = load("data/processed/train.csv")
test = load("data/processed/test.csv")

out = "reports/deepchecks"
integrity_report = (
    data_integrity().run(train).save_as_html(f"{out}/integrity.html", as_widget=False)
)
apply_report_theme(integrity_report)

train_test_report = (
    train_test_validation().run(train, test).save_as_html(f"{out}/train_test.html", as_widget=False)
)
apply_report_theme(train_test_report)

model = joblib.load("models/model.joblib")

model_report = (
    model_evaluation().run(train, test, model).save_as_html(f"{out}/model.html", as_widget=False)
)
apply_report_theme(model_report)

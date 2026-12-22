import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

from predictive_maintenance_mlops.features import AIR, PROC, RPM, TORQUE, WEAR, DerivedFeatures


def make_data(n=400):
    rng = np.random.default_rng(0)
    X = pd.DataFrame(
        {
            "Type": rng.choice(["L", "M", "H"], n),
            AIR: rng.uniform(295, 304, n),
            PROC: rng.uniform(306, 313, n),
            RPM: rng.uniform(1200, 2800, n),
            TORQUE: rng.uniform(5, 75, n),
            WEAR: rng.uniform(0, 250, n),
        }
    )
    y = ((X[TORQUE] * X[WEAR] > 9000) | (X[TORQUE] < 8)).astype(int)
    return X, y


def build(seed):
    pre = ColumnTransformer(
        [("type", OneHotEncoder(sparse_output=False), ["Type"])], remainder="passthrough"
    )
    clf = XGBClassifier(n_estimators=30, max_depth=3, random_state=seed, n_jobs=1)
    return Pipeline([("derive", DerivedFeatures()), ("pre", pre), ("clf", clf)])


def test_same_seed_gives_same_predictions_and_metric():
    X, y = make_data()
    m1 = build(42).fit(X, y)
    m2 = build(42).fit(X, y)
    p1, p2 = m1.predict_proba(X)[:, 1], m2.predict_proba(X)[:, 1]
    assert np.array_equal(p1, p2)
    assert average_precision_score(y, p1) == average_precision_score(y, p2)

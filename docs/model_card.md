# Model Card: AI4I machine failure classifier

## Model
- Registry name: `ai4i-failure-model` (MLflow)
- Type: XGBoost classifier in a scikit-learn Pipeline with derived features (`temp_diff`, `power`, `strain`)
- Calibration: sigmoid (3-fold)
- Hyperparameters: 300 trees, max depth 4, learning rate 0.05, subsample 0.8, colsample_bytree 0.8
- Author: Lyes Arab, SE4AI 2026/27, University of Bari Aldo Moro

## Intended use
Course project. Given one operating reading of a milling machine, the model estimates whether that reading corresponds to a failure.

**Out of scope:** forecasting future failures, estimating remaining useful life, and any decision on real equipment. The model was never validated on real plant data.

## Inputs and outputs
- Inputs: product type (L, M, H), air temperature (K), process temperature (K), rotational speed (rpm), torque (Nm), tool wear (min)
- Outputs: failure probability, flag, risk level
- Risk levels: high from 0.21, medium from 0.105 to below 0.21, low below 0.105

## Data
AI4I 2020 (synthetic), 80/20 split with seed 42: 8000 training rows and 2000 test rows. See `dataset_card.md`.

## Decision threshold
The threshold is **0.21**, chosen on out-of-fold training predictions by minimising `10 x false negatives + 1 x false positives`. The ratio of 10 is an **assumption**, not a measured cost. The minimum recall target (0.80, also an assumption) is met: out-of-fold recall is 0.845.

| Cost ratio | 2 | 5 | 10 | 20 | 50 |
|---|---|---|---|---|---|
| Threshold | 0.43 | 0.29 | 0.21 | 0.04 | 0.01 |

The threshold depends strongly on this assumption.

## Test results
The test set was evaluated once, after model, calibration and threshold were frozen. It has 2000 rows, 68 of them failures.

| Metric | Value | 95% bootstrap CI |
|---|---|---|
| PR-AUC | 0.864 | 0.789 to 0.927 |
| Recall | 0.853 | 0.758 to 0.934 |
| Precision | 0.734 | 0.633 to 0.833 |
| F2 | 0.826 | 0.744 to 0.891 |
| Brier score | 0.0097 | 0.0062 to 0.0135 |

Confusion matrix: 1911 true negatives, 21 false positives, 10 false negatives, 58 true positives.

### By product type
| Type | Rows | Failures | PR-AUC | Recall | Precision |
|---|---|---|---|---|---|
| L | 1200 | 47 | 0.924 | 0.915 | 0.741 |
| M | 600 | 17 | 0.765 | 0.765 | 0.765 |
| H | 200 | 4 | 0.476 | 0.500 | 0.500 |

### By tool wear (minutes)
| Tool wear | Rows | Failures | PR-AUC | Recall | Precision |
|---|---|---|---|---|---|
| 0-100 | 953 | 20 | 0.937 | 1.000 | 0.769 |
| 100-200 | 885 | 20 | 0.896 | 0.950 | 0.704 |
| >200 | 162 | 28 | 0.776 | 0.679 | 0.731 |

## Limitations
- The data is synthetic and most failures follow explicit rules, so these scores say little about a real plant.
- There are only 68 test failures, so the intervals are wide.
- Performance is weaker above 200 minutes of tool wear: 9 of the 10 missed failures are there.
- Type H has only 4 test failures, too few to draw a conclusion.
- There is no time axis, so this is not an early-warning system.

# Dataset Card: AI4I 2020 Predictive Maintenance

## Source and license
S. Matzka, "Explainable Artificial Intelligence for Predictive Maintenance Applications", AI4I 2020.
UCI Machine Learning Repository, https://doi.org/10.24432/C5HS5C.
License: CC BY 4.0.

## Nature
**Synthetic** data modelled on a milling machine: 10000 rows, no missing values.

## Columns
| Column | Role |
|---|---|
| UDI, Product ID | Identifiers, not used |
| Type (L, M, H) | Input |
| Air temperature [K] | Input |
| Process temperature [K] | Input |
| Rotational speed [rpm] | Input |
| Torque [Nm] | Input |
| Tool wear [min] | Input |
| Machine failure | Target |
| TWF, HDF, PWF, OSF, RNF | Failure modes, excluded to prevent target leakage |

## Failure rules, as described by the source
- TWF: tool wear failure or replacement at a random wear time between 200 and 240 minutes
- HDF: temperature difference below 8.6 K and rotational speed below 1380 rpm
- PWF: power below 3500 W or above 9000 W
- OSF: tool wear x torque above 11000 (L), 12000 (M) or 13000 (H) minNm
- RNF: random failure with a 0.1% chance, independent of the process values

## Class balance and split
| Set | Rows | Failures | Rate |
|---|---|---|---|
| Train | 8000 | 271 | 3.39% |
| Test | 2000 | 68 | 3.40% |
| Total | 10000 | 339 | 3.39% |

## Label audit
- Failures with no failure mode flagged: 9
- Rows with RNF = 1 but Machine failure = 0: 18
- Decision taken: labels kept as published.

## Limitations
- Synthetic, rule-based data that may not represent real machines.
- No time axis or machine history.
- Random failures cannot be predicted from the inputs.

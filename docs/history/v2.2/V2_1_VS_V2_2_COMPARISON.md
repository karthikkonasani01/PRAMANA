# PRAMANA v2.1 vs v2.2

* **v2.1** is preserved under git tag `v2.1`, with results and models archived in `results_archive/v2.1_2026-12-02/`.
* **v2.2** was developed on branch `v2.2-dev`, frozen at tag `v2.2-freeze`, and tested once at tag `v2.2-final-test`.

## 1. Fair comparison: both systems frozen, same untouched records (2018–2022, n = 1,020)

| Metric | v2.1 | v2.2 | Better |
|---|---:|---:|---|
| **Prediction** | | | |
| Mean \|log error\| | 0.1125 | **0.1077** (Δ −0.0048, CI −0.0068 to −0.0029) | v2.2 |
| MAPE | 11.55% | **11.28%** | v2.2 |
| R² | 96.38% | **96.59%** | v2.2 |
| MAE / RMSE (t/ha) | 0.532 / 1.223 | **0.509 / 1.188** | v2.2 |
| **80% interval** | | | |
| Coverage | 73.9% | **86.1%** | v2.2 (closer to nominal; slightly over) |
| Median width | **0.252** | 0.335 | v2.1 (narrower, but under-covers) |
| **Verification of model predictions** (each engine judges its own predictor's values) | | | |
| AUROC / AUPRC | **76.9 / 26.7** | 74.1 / 22.5 | v2.1 |
| Accept / review / flag % | 72.2 / 24.4 / 3.4 | 86.3 / 12.7 / 1.1 | — |
| False rejection | 1.53% | **0.51%** | v2.2 |
| False acceptance | **40.0%** | 70.7% | v2.1 |
| Unreliable among accepted | **4.4%** | 6.0% | v2.1 |
| FLAG recall | **15.0%** | 6.7% | v2.1 |
| Non-acceptance recall (FLAG or REVIEW) | **60.0%** | 29.3% | v2.1 |
| Accepted MAPE | **8.7%** | 9.9% | v2.1 |
| **Claims** | | | |
| Injected entry errors accepted / flagged | 1.42% / 60.8% | **0.22% / 88.3%** | v2.2 |
| Genuine official yields flagged | 4.1% | **2.7%** | v2.2 |
| No local history | 100% FLAG (development) | **100% REVIEW** | v2.2 (Task 7) |
| **Data** | | | |
| Unverified inputs used | NASA POWER, SoilGrids | **none** | v2.2 |

## 2. Against the benchmark given for v2.1 (2015–2017)

The v2.1 values were measured on untouched 2015–2017 data. The v2.2 values for the same years are **development results**, so this is indicative only:

* they come from forward-chained models fitted on earlier years;
* those years were also used to select v2.2 and calibrate its interval;
* there are 622 records (Rabi 2017 is included, with rainfall missing), not 563.

| Metric | v2.1 (563 records, untouched then) | v2.2 (622 records, development) |
|---|---:|---:|
| Predictor R² | 93.78% | 94.23% |
| Predictor MAE (t/ha) | 0.681 | 0.664 |
| Predictor RMSE (t/ha) | 1.450 | 1.414 |
| Predictor MAPE | 18.18% | 17.91% |
| Verification AUROC | 83.87% | 77.64% |
| Conformal-only AUROC | 85.01% | — (dev conformal-only: 67.9% over 2008–17) |
| Accepted MAPE | 11.54% | 11.66% |
| False rejection | 4.10% | 7.73% |
| Unreliable among accepted | 8.01% | 8.03% |
| FLAG recall | 32.97% | 29.17% |
| Acceptance coverage | 64.30% | 58.04% |
| Entry errors accepted | 1.17% | 0.18% |
| Genuine reported yields flagged | 11.19% | 4.02% |
| 80% interval coverage | 70.16% | 80.39% |

## 3. What changed, and whether it was kept

| # | Change | Issue it addressed | Evidence | Kept? |
|---|---|---|---|---|
| 1 | Version-checked portable serialisation | Models failed under pandas 2.x (StringDtype TypeError) or could load silently in other versions | `reports/v22/serialization_check.txt`; 22 tests | **Yes** |
| 2 | NASA POWER and SoilGrids excluded | Provenance unverifiable | No measurable accuracy loss (ΔMALE CIs include 0) | **Yes** |
| 3 | M6-H predictor (history dynamics only) | Weather and soil groups added nothing; the simplest defensible model | Final: significantly better than M1, M2 and v2.1 | **Yes** |
| 4 | Normalised conformal interval (N5) and "not calibrated" flag | 70% coverage | Final 86.1% vs 73.9% | **Yes** |
| 5 | Three-class risk, unconditional P(error > 30%) | v2.1 risk was conditional on not borderline | Dev ECE 0.045 → 0.023. Final: under-predicts under shift. | **Yes** (interpretation is correct; calibration did not transfer) |
| 6 | Claim check (interval position + claim risk) | v2.1 structure flagged 28% of genuine yields (dev) | Final: errors accepted 1.42 → 0.22%; genuine flagged 4.1 → 2.7% | **Yes** |
| 7 | Abstention without local history | Unjustified FLAG of no-history cases | 100% REVIEW; vetoes kept | **Yes** |
| 8 | Accept rule for predictions (risk ≤ dev base rate) | — | **Final: 70.7% false acceptance vs 40.0%** | **Kept as frozen; known failure** |
| 9 | Heat thresholds advisory | Metric mismatch | No daily data, so downgraded | **Yes** |
| 10 | Provenance of every input; no average-filling | Missing data treated as typical | Tests; UI | **Yes** |

## 4. Net assessment

v2.2 is better on data integrity, prediction, interval calibration, claimed values and missing-data behaviour.

**On the 2018–2022 test, v2.2 is worse than v2.1 at withholding acceptance from its own unreliable predictions** (non-acceptance recall 29% vs 60%). The cause is identified in `docs/history/v2.2/FINAL_VERIFICATION_RESULTS.md` §4. It cannot be fixed without a new untouched test set, so it is reported, not tuned.

A user who mainly verifies model predictions in years without rainfall data should treat v2.2 ACCEPT as weaker evidence than v2.1 ACCEPT.

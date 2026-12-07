# Verification calibration report (v2.3)

**Sources**
* `reports/tables/v23/cand_calibration.csv` (development)
* `reports/tables/v23_regression/calibration_by_group.csv` (2018–2022, previously seen)
* Figure: `reports/figures/v23/calibration.png`

**Partitions are temporal and separate.** The risk model is fitted on years < Y. The calibrator is fitted on forward-chained out-of-fold cases of the preceding years. No calibrator ever sees evaluation or 2018–2022 labels.

## 1. Calibration methods (V3, development 2008–2017, 1,753 cases, 226 unreliable)

| Method | Mean predicted (observed 12.89%) | Brier | Log loss | ECE |
|---|---:|---:|---:|---:|
| Uncalibrated | 12.73% | 0.0951 | 0.3210 | 0.027 |
| **Platt (sigmoid), selected** | 13.09% | **0.0947** | **0.3208** | **0.019** |
| Isotonic | 12.92% | 0.0949 | 0.3631 | 0.024 |

**Isotonic overfits.** Each inner set held 150–700 cases with 20–90 unreliable, too few for its step function, so its log loss is clearly worse. It was not used. The same ordering holds for V4 and V5.

**Final v2.3 calibrator**
* Platt on 761 forward-chained out-of-fold cases of 2014–2017, 117 of them unreliable: a = 0.667, b = −0.445 (`models/engine_v23.yaml`).
* With a < 1, the raw logistic risks are pulled towards the mean. The raw model was over-confident out of fold.

## 2. Calibration by group (V3 + Platt, development)

Groups with fewer than 10 unreliable cases are marked as not assessable.

| Group | n | Unreliable | Mean predicted | Observed | ECE |
|---|---:|---:|---:|---:|---:|
| Rice | 519 | 41 | 8.2% | 7.9% | 0.017 |
| Maize | 391 | 50 | 12.7% | 12.8% | 0.014 |
| Wheat | 177 | 15 | 8.3% | 8.5% | 0.013 |
| Potato | 237 | 37 | 19.2% | 15.6% | 0.054 |
| Sorghum | 179 | 28 | 14.6% | 15.6% | 0.073 |
| Soybean | 124 | 32 | 22.9% | 25.8% | 0.088 |
| Cassava / Sweet potato | 57 / 69 | 11 / 12 | 19.0 / 17.2% | 19.3 / 17.4% | 0.056 / 0.042 |
| 2015 (drought) | 205 | 49 | 17.6% | **23.9%** | 0.076 |
| 2017 | 209 | 17 | 17.7% | **8.1%** | 0.095 |
| Other years (2008–2014, 2016) | 139–208 each | 14–30 | 9.1–16.9% | 8.0–15.1% | 0.032–0.058 |
| Pattern: full history (3+ records, last year, district) | 1,383 | 140 | 9.5% | 10.1% | 0.016 |
| Pattern: 3+ records, no district | 94 | 13 | 12.7% | 13.8% | 0.034 |
| Pattern: < 3 records, no last year | 104 | 53 | 50–57% | 48–53% | 0.08–0.12 |
| Pattern: < 3 records, last year present, no district | 82 | 9 | 16.9% | 11.0% | not assessable |

**Calibration is good by crop and by evidence pattern. By year it is not:** single years are under-predicted (2015 drought) or over-predicted (2017). Year-level shocks cannot be predicted from history, and this limits any probability statement for a single season.

## 3. Evidence patterns with too few data

**Rule.** A pattern counts as supported only with ≥ 100 calibration cases and ≥ 10 unreliable cases in the final calibration set (2014–2017). Only the full-history pattern (`hist3+|lag1|dist1`) qualified.

**Display.** For every other pattern, the API and web app show the value as a **"risk score (not a calibrated probability for this evidence pattern)"** (`risk_is_calibrated_probability = false`).

**Decisions are unchanged.** Abstaining on these patterns (V6) was evaluated and not selected (`docs/verification_v2.3/VERIFICATION_MODEL_COMPARISON.md` §3). Cases with fewer than 3 records already cannot be ACCEPTED, because they lack a calibrated interval.

## 4. 2018–2022 (previously seen regression benchmark)

| | Mean risk (observed 7.35%) | Brier | Log loss | ECE |
|---|---:|---:|---:|---:|
| v2.2 | 3.16% | 0.0655 | 0.2627 | 0.042 |
| **v2.3** | 11.97% | **0.0652** | **0.2483** | 0.046 |
| Missingness-aware V4 | 11.88% | 0.0652 | 0.2482 | 0.045 |
| Gradient boosting V5 | 12.69% | 0.0679 | 0.2550 | 0.056 |
| Conformal only V2 | 14.25% | 0.0710 | 0.2702 | 0.069 |

**The direction of mis-calibration changed.**
* v2.2 **under-predicted** risk by more than half, which caused the over-acceptance.
* v2.3 **over-predicts** (12.0% vs 7.4%) because 2018–22 errors were smaller than the 2014–2017 errors it was calibrated on (including the 2015 drought).
* Over-prediction is the conservative direction for a verifier: it moves cases to REVIEW, not wrongly to ACCEPT.
* Brier and log loss improve slightly; ECE is about the same (0.046 vs 0.042).

**By year, 2018–22:** v2.3's mean risk is 10.8–13.0% against observed 5.6–8.8%. It over-predicts in every year, and ECE ranges from 0.029 to 0.062.

**By crop:** only Maize, Sorghum and Soybean have ≥ 10 unreliable cases.

| Crop | Predicted | Observed |
|---|---:|---:|
| Maize | 11.3% | 7.3% |
| Sorghum | 17.6% | 16.7% |
| Soybean | 21.5% | 15.9% |

## 5. Conclusion

* **The risk is now interpretable as an unconditional chance of a > 30% error.** It is calibrated on out-of-fold development data, and missing rainfall cannot move it.
* **Its absolute level is not guaranteed under a new error regime.** In 2018–22 it is conservative by about 4.6 points.
* **The ACCEPT threshold relies less on that level.** It is set by a false-acceptance target on out-of-fold data rather than equated with the base rate.

# Final supported research claims (v2.3 research release)

**Rule.** A claim may be made in the manuscript only if this file lists it as SUPPORTED, with the wording limits given. Every value is re-computed by `scripts/37_release_audit.py` (`reports/tables/release/audit_checks.csv`).

## A. Supported claims

| # | Claim (use this wording or narrower) | Evidence | Strength |
|---|---|---|---|
| A1 | The base paper's reported accuracy relies on a random split in which every test row has a same-crop, same-year, same-yield twin in training; under a temporal split its GBR is no better than a crop-mean baseline. | `reports/BASE_PAPER_REPRODUCTION_FINAL.md` (temporal R² 94.75% vs crop-mean 94.01%) | Reproduced on the public data |
| A2 | A ridge model on yield-history dynamics (M6-H) predicts 2018–2022 state-level official yields with R² 96.59%, MAPE 11.28%, MAE 0.509 t/ha. It is significantly more accurate than last year's yield, the 3-year mean and the v2.1 predictor. | `reports/tables/v22_final/prediction_*.csv`; state-year bootstrap CIs | **Untouched temporal test** (frozen before 2018+ was read) |
| A3 | At state level, weather (IMD rainfall, NASA POWER) and SoilGrids soil add no measurable accuracy once yield history is used. | `reports/tables/v22/predictor_group_benefit.csv` (CIs include 0) | Development (nested temporal) |
| A4 | A normalised split-conformal interval gives 86.1% coverage at nominal 80% on 2018–2022, against 73.9% for v2.1's interval. Records with fewer than 3 earlier observations under-cover (63%) and are flagged as not calibrated. | `reports/tables/v22_final/interval_coverage.csv` | Untouched test (frozen) |
| A5 | Using evidence availability (missing rainfall) as a risk feature caused systematic under-estimation of error risk when that evidence was missing for every case: v2.2 accepted 70.7% of unreliable predictions on 2018–2022. | `VERIFICATION_ROOT_CAUSE_REPORT.md`; reproduced by stress test S1 | Root-cause analysis + controlled experiment |
| A6 | A weather-independent, Platt-calibrated logistic risk model with risk-coverage thresholds (v2.3) removes that failure mode. On the previously inspected 2018–2022 benchmark it lowered false acceptance from 70.7% to 52.0% (paired CI −28.3 to −9.3 points) at 79.7% coverage and 2.5% false rejection. | `V2_2_VS_V2_3_VERIFICATION_RESULTS.md`, S1 stress test | **Retrospective:** must be stated as a previously inspected benchmark, not external validation |
| A7 | The framework detects submitted-yield entry errors: 88.3% of injected unit / entry errors are flagged and 0.22% accepted, while 2.65% of genuine official yields are flagged. | `reports/tables/v22_final/cases_{errors,claims}.csv.gz` | Untouched for v2.2 (frozen); injected-error typology is synthetic |
| A8 | Without local history the framework abstains (REVIEW) rather than flagging, while agronomic vetoes still catch physically impossible values. | No-history cases 100% REVIEW (2018–22, development) | Simulated new region |
| A9 | Accepted model predictions are more accurate than all predictions: MAPE 8.99% vs 11.28% (2018–22), and unreliable among accepted 4.8% vs 7.35%. | v2.3 benchmark | Previously inspected benchmark |
| A10 | All results are reproducible from a clean environment, and the evaluation protocol (freezes, hashes, tags) is auditable. | `FINAL_TEST_AND_REPRODUCIBILITY_REPORT.md` | Reproduction checks |

## B. Claims NOT supported (do not make them)

| # | Claim | Why not |
|---|---|---|
| B1 | PRAMANA verification is **model-agnostic** or superior across prediction algorithms | The v2.3 risk model is trained on M6-H's own errors and uses M6-H's interval as features. Only the v1 engine was evaluated on two GBR predictors (2012–14, before the current protocol). No cross-predictor evaluation of v2.3 exists. |
| B2 | v2.3 performance is **independently / externally validated** | 2018–2022 was inspected before v2.3 was designed; no newer period exists |
| B3 | The verifier achieves AUROC ≥ 80%, false acceptance ≤ 40% or FLAG recall ≥ 30% | Measured 73.5%, 52.0% and 10.7% (2018–22) |
| B4 | v2.3 ranks errors better than v2.2 or than a conformal-width check | AUROC −0.68 vs v2.2 (n.s.); +3.8 vs conformal-only (CI −1.8 to 10.1) |
| B5 | The risk for a **submitted value** is a calibrated probability that the value is wrong | No claim-specific calibration; it is reported as a plausibility score |
| B6 | Every displayed risk is a calibrated probability | Only the full-history evidence pattern (917/1,020) is calibrated; the others are labelled "risk score" |
| B7 | Weather or soil evidence improves yield prediction or verification | Not measurable (A3); post-2017 rainfall missing |
| B8 | Field-, farm- or district-level applicability | All models are state × crop × season |
| B9 | Perfect calibration in every year | Year-level shocks: 2015 under-predicted, 2017 and 2018–22 over-predicted |
| B10 | Expert-validated agronomic thresholds | No agronomist review; 5 heat thresholds unsupported, now advisory |
| B11 | The base paper's MAE was reproduced | Not reproduced (ours 3.4× higher; cause unknown) |
| B12 | NASA POWER / SoilGrids data are verified | Re-acquisition blocked; both excluded |

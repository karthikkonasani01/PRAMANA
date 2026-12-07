# Verification root cause report: why v2.2 accepted 70.7% of unreliable predictions

**Sources**
* `scripts/30_v23_root_cause.py` → `reports/tables/v23/root_cause_*.csv`, `root_cause_summary.json`
* `scripts/32_v23_rain_stress.py` → `reports/tables/v23/s1_*`

The analysis changes nothing: it uses the frozen v2.2 risk model and the saved case files.

## 1. The v2.2 metrics reproduce exactly from case-level data

| Metric (2018–2022, 1,020 predictions, 75 unreliable) | Reported | Recomputed |
|---|---:|---:|
| AUROC / AUPRC | 74.12 / 22.46 | 74.12 / 22.46 |
| False acceptance / false rejection | 70.67% / 0.51% | 70.67% / 0.51% |
| FLAG recall / non-acceptance recall | 6.67% / 29.33% | 6.67% / 29.33% |
| Acceptance / unreliable among accepted / accepted MAPE | 86.27% / 6.0% / 9.86% | 86.27% / 6.02% / 9.86% |
| Unreliable cases: ACCEPT / REVIEW / FLAG | 53 / 17 / 5 | 53 / 17 / 5 |
| Mean risk vs observed rate | 3.16% vs 7.35% | 3.16% vs 7.35% |

Risk recomputed from the frozen model matches the recorded risk to within 1e-15.

## 2. Inputs and coefficients

**The model.** The v2.2 risk model is a three-class logistic regression on 13 standardised inputs plus a crop one-hot. Most coefficients are small. The largest are:

| Input | Coefficient (per SD) |
|---|---:|
| Previous-year yield missing | +0.30 |
| Deviation from last year | +0.23 |
| District history missing | +0.18 |
| OOD score | +0.17 |
| Missing rainfall | **−0.12** |

**Why the rainfall coefficient matters despite its size.** Rainfall was missing for only 2.4% of training cases, so its standard deviation is small (≈ 0.15). A record with rainfall missing therefore sits about **6.4 SD** from the training mean.

Per-feature change in mean log-odds, 2018–22 vs development (`root_cause_feature_shift.csv`):

| Input | Change in log-odds |
|---|---:|
| **Missing rainfall** | **−0.80** |
| OOD | −0.08 |
| Previous-year missing | −0.06 |
| Deviation from last year | −0.04 |
| All others | \|change\| ≤ 0.03 |

## 3. Same cases with and without rainfall (development, evidence removed, nothing invented)

**Setup.** 2,426 development cases with observed rainfall were scored by the frozen v2.2 risk model twice: as recorded, and with rainfall deviation and weather stress removed.

| | With rainfall | Rainfall removed |
|---|---:|---:|
| Mean risk (observed unreliable rate 13.6%) | 13.6% | **4.7%** |
| Cases whose risk went down | — | **100%** (median −75%) |
| Share with risk ≤ τ_accept | 68.5% | **91.5%** |
| Unreliable cases below τ_accept | 30.0% | **66.7%** |
| AUROC | 79.6 | 79.5 |

**Missing evidence lowers the estimated risk.** The coefficient was learned from the only rainfall-missing development cases: 59 Rabi-2017 records, of which 3 were unreliable (5.1%). Those cases happened to be easy. The model generalised "missing rainfall = safe", and in 2018–2022 rainfall is missing for every record.

**The test that reproduces it (S1).** Hold out years 2008–2016, train with the 2017 subset included, and evaluate with rainfall removed:

| v2.2 on the held-out year | As recorded | Rainfall removed |
|---|---:|---:|
| Mean risk | 13% | 4% |
| Acceptance | 67% | 81% |
| False acceptance | 33.0% | **55.5%** |
| FLAG recall | 22.5% | 8.1% |
| False rejection | 4.9% | 0.1% |

## 4. Ranking vs calibration vs threshold

| Component | Finding |
|---|---|
| **Ranking** | Largely intact. Removing rainfall leaves development AUROC at 79.5 (79.6 before). On 2018–22, AUROC is 74.1 against 78.6 in development; part of that drop comes from the lower base rate (7.4% vs 13%). |
| **Calibration** | **Broken.** Mean predicted risk 3.2% against 7.4% observed; ECE 0.042. Reliability curve in `reports/figures/v23/calibration.png`. |
| **Threshold** | **Broken.** τ_accept = 0.134 is a fixed *probability*: the development base rate. When all risks are shifted down, 86% fall below it. Had v2.2's ranking been cut at the development coverage (69%), false acceptance on 2018–22 would have been **34.7%** instead of 70.7%. |

## 5. Correlated and redundant inputs (development, |r| ≥ 0.6)

| Pair | r |
|---|---:|
| sd_log – log interval width | 0.94 (the interval is σ-normalised) |
| n_prev – interval calibrated | 0.90 |
| sd_log – deviation from 3-year mean | 0.68 |
| n_prev – previous-year missing | −0.66 |
| sd_log – deviation from last year | 0.63 |
| Interval width – OOD | 0.62 |
| n_prev – district missing | −0.61 |
| Deviation from 3-year mean – interval width | 0.61 |

**Effect.** With C = 0.1 these redundancies cost little ranking, but they spread the signal across correlated coefficients. They are **not** the cause of the failure.

## 6. Probability interpretation

**On its own training cases the model is unconditional and calibrated:** v2.2's three-class P(unreliable) averages 13.40% against an event rate of 13.40%.

**It stops being calibrated when an input's availability pattern changes.** Here that pattern is rainfall missing everywhere.

## 7. Why the 53 unreliable predictions were accepted

* **Their risk was low,** well below τ_accept. Median 2.8%, maximum 12.0%; 85% were below half of τ_accept.
* **They looked like typical, well-documented records.** Median 5 earlier records, median volatility 0.16, and **no** Historical warning.
* **The errors were sudden shocks the history could not foresee.** 77% of actual yields fell outside the 80% interval, and 62% were below the prediction (median actual/predicted = 0.73). Maize (13), sorghum (12), potato (9) and soybean (7) account for most of them.

## 8. Conclusion

**Root cause.**
* A **calibration and threshold failure under an evidence-availability shift.** An availability indicator learned from 59 unrepresentative cases lowered every risk, and the fixed-probability ACCEPT threshold turned that into mass acceptance.
* **Ranking was only a secondary contributor.**

**Requirements for the fix.**
* Missing evidence must never be able to lower the risk.
* Calibration must be estimated on out-of-fold data.
* Thresholds must come from a risk-coverage policy.

These are what v2.3 implements (`docs/verification_v2.3/VERIFICATION_MODEL_COMPARISON.md`).

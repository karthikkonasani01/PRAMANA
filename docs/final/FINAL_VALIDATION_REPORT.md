# Final validation report: one controlled optimisation and validation cycle (2026-12-05)

**Branch:** `final-research-validation`, created from tag `v2.3-release`.

**Pre-registration:** tag `final-validation-prereg`. It holds the selection result and the independent-test script, committed before any 2023-24 or 2024-25 outcome was evaluated.

**Final tag:** `final-research-validation`.

**Outcome in one line:** no candidate verifier improved on v2.3, so v2.3 is retained unchanged. Three things were achieved instead:
* three data blockers were resolved;
* the verifier's weakness was traced to its root cause;
* the frozen system was evaluated once on genuinely unseen official records.

## 1. What was protected

| Protected result | Status after this cycle |
|---|---|
| M6-H, conformal interval, v2.3 verifier, Platt calibration, thresholds, agents, claim rule | Byte-identical to `v2.3-release` (`git diff v2.3-release -- models configs pramana frontend` is empty). Test `test_frozen_release_files_unchanged`. |
| 2018–2022 R² 96.59%, MAPE 11.28%, interval coverage 86.08%, entry errors flagged 88.29% / accepted 0.22% | Unchanged. `scripts/37_release_audit.py` 30/30 PASS. |
| 182 tests | 182 + 8 new = **190 passed** |
| Website | Not touched |

## 2. Data acquisition (actual attempts)

The workspace shell cannot reach Indian government or NASA hosts (proxy refusal). Every acquisition therefore ran in the built-in browser on the user's computer:
* raw bytes were reduced there;
* each transferred table was checked against a SHA-256 computed in the browser.

| Source | Result | Status |
|---|---|---|
| **IMD 0.25° daily gridded rainfall** and **IMD 1° daily Tmax**, 1997–2024 | 56 official yearly binary files (about 750 MB) downloaded; SHA-256 per file recorded; reduced to state × year statistics (seasonal totals, dry spells, rainy days, mean Tmax, heat days); 28/28 year lines hash-verified | **ACQUIRED.** Rainfall after 2017 is no longer missing. Agreement with the sub-divisional series 1997–2017: median within-state r = 0.87 (Jun–Sep), 0.96 (Oct–Mar). |
| NASA POWER (provenance) | Live API v2.10.1 (same version as recorded) | **VERIFIED.** 13,858 / 13,860 values identical; 2 differ by 0.01 (rounding boundary) |
| ISRIC SoilGrids (provenance) | Live API, 53 recorded locations | **VERIFIED.** Byte-identical rebuild |
| DES APY 2023+ (`data.desagri.gov.in`) | Site did not load from the user's browser (navigation failed twice) | BLOCKED |
| **UPAg** (Ministry of Agriculture, DA&FW) "APY Major States" | State yields 2018-19 to 2024-25 for rice, wheat, maize, jowar and soybean (kg/ha), retrieved through the dashboard's data callback and hash-verified. The UPAg Open API needs a registered account and was not used. | **ACQUIRED.** 66 series match the DES panel on 2018–2022 (median \|log ratio\| 0.0003), giving 132 unseen records. |
| Kaggle / ECOCROP licences | No new information | Unchanged: do not redistribute |

Definitions, alignment and leakage guards are documented in:
* `scripts/39_imd_gridded_features.py`;
* `data/external/*/SOURCE.md`;
* `docs/final/FINAL_DATASET_VERIFICATION.md`.

Crop-season alignment of the IMD features:
* KH = Jun–Sep of year Y;
* RB = Oct–Dec of Y plus Jan–Mar of Y+1;
* SM = Apr–May only (approximation; March is not separable);
* AN = calendar year.

Normals come from crop years 1997–2017 only (tested). The features are known only after the season ends. That suits the verifier, which runs after the season, and they are never given to the predictor.

## 3. Methodology of the optimisation

**Labels.** Genuine chronological out-of-fold APE of the frozen M6-H prediction above 30%. Evaluation data were never re-balanced.

**Selection data: development years only.** Forward chaining, evaluation years 2008–2017 (1,753 cases), the same protocol as v2.3:
* model fitted on years before Y;
* Platt calibration and thresholds fitted on inner out-of-fold years;
* the v2.3 policy applied.

**Candidates.** V3 is the v2.3 verifier; the others are:
* K1: cost-sensitive logistic regression;
* K2: logistic regression with C and class weight tuned (nested);
* K3: pairwise interactions;
* K4: RBF SVM;
* K5: random forest;
* K6: logistic + random-forest ensemble;
* E1: V3 plus IMD evidence (rainfall departure signed and absolute, dry-spell, heat-day and Tmax anomalies);
* E2: random forest plus IMD evidence.

**Not repeated (already tested in v2.3):**
* the missingness-aware logistic model;
* gradient boosting (HistGradientBoosting).

XGBoost, LightGBM and CatBoost were not run: they are the same model family as the gradient boosting tested in v2.3, which was not better.

**Adoption rule (fixed before running).** Versus V3 (paired state-year cluster bootstrap, 1,000 resamples), a candidate needs all of:
* an AUROC gain with 95% CI lower bound > 0;
* false acceptance at matched coverage with CI upper bound ≤ +2 points;
* false rejection ≤ 5.5% and coverage ≥ 50%.

It is then rejected if its benchmark AUROC difference has CI upper bound < 0.

## 4. Results

### 4.1 Development (selection data, 2008–2017)

| | V3 | K1 | K2 | E1 | K3 | K4 | K5 | K6 | E2 |
|---|---|---|---|---|---|---|---|---|---|
| AUROC | **78.35** | 78.78 | 77.94 | 78.46 | 78.11 | 74.21 | 78.06 | 78.73 | 78.18 |
| ΔAUROC vs V3 (95% CI) | — | +0.43 (−0.14, 1.01) | −0.41 (−1.18, 0.28) | +0.11 (−0.63, 0.79) | −0.24 (−1.35, 0.75) | −4.14 (−6.01, −2.20) | −0.29 (−1.92, 1.21) | +0.38 (−0.77, 1.47) | −0.17 (−1.70, 1.43) |
| AUPRC | 40.50 | 39.72 | 39.86 | 39.83 | 40.12 | 28.48 | 38.01 | 39.80 | 37.68 |
| False acceptance, policy % | 36.73 | 34.07 | 37.61 | 34.96 | 35.40 | 34.07 | 34.96 | 36.28 | 37.61 |
| False acceptance at matched coverage (69.2%) | 32.30 | 31.86 | 34.07 | 32.30 | 34.07 | 33.19 | 34.96 | 32.30 | 33.63 |
| FLAG recall at 5% false rejection | 39.82 | 38.94 | 39.38 | 38.50 | 37.61 | 26.11 | 37.61 | 39.38 | 38.50 |
| False rejection, policy % | 5.36 | 5.94 | 6.60 | 5.19 | 5.36 | 6.10 | 5.94 | 5.61 | 5.61 |
| Qualifies | — | no | no | no | no | no | no | no | no |

**Selection: V3 retained.** No candidate has an AUROC gain whose confidence interval excludes zero. The support vector machine is significantly worse.

### 4.2 Retrospective regression benchmark 2018–2022 (previously inspected; reporting only)

| | V3 refit | K1 | K2 | E1 | K5 |
|---|---|---|---|---|---|
| AUROC | 73.46 | 73.81 | 74.21 | 72.95 | 73.26 |
| ΔAUROC vs V3 (95% CI) | — | +0.35 (−0.33, 1.02) | +0.75 (−0.25, 2.00) | −0.51 (−1.82, 0.73) | −0.20 (−2.84, 2.36) |
| False acceptance at matched coverage (78.6%) | 48.00 | 49.33 | 48.00 | 48.00 | 49.33 |
| FLAG recall at 5% FR | 26.67 | 25.33 | 33.33 | 26.67 | 29.33 |

These match the development conclusion: no reliable gain. The +6.7-point FLAG recall of K2 has a CI of −4.2 to +12.5.

**Operating points of the frozen ranking on 2018–2022:**

| Accepted share | False acceptance | Non-acceptance recall |
|---|---|---|
| 70% | 38.7% | 61.3% |
| 78.7% (V3 refit's policy coverage) | 48.0% | 52.0% |
| 79.7% (frozen engine policy, incl. vetoes and evidence rules) | 52.0% | 48.0% |

At about 70% coverage the false-acceptance, non-acceptance-recall and coverage targets would be met together. That operating point was found **on an inspected benchmark**, so it is reported and **not adopted**: it would be a post-hoc threshold change. The gap arises because the absolute thresholds drift when the unreliable rate falls from 12.9% to 7.4%. A coverage-based policy is future work, to be validated prospectively.

The V3 refit reproduces the frozen v2.3 uncalibrated risks exactly (maximum difference 0.0; test `test_v3_refit_reproduces_frozen_v23_risk_ranking`). The official v2.3 policy figures remain those of the frozen engine:
* false acceptance 52.0%;
* coverage 79.7%;
* threshold calibration set of 761 cases.

The refit's calibration set contains 914 cases, which shifts the thresholds slightly; 98.7% of decisions are identical.

### 4.3 Independent evaluation on genuinely unseen official data (pre-registered, run once)

**Records.** 66 state × crop × season series, each evaluated in 2023-24 and 2024-25: 132 records, of which 11 are unreliable (APE > 30%).
* Source: UPAg / DA&FW.
* Crops: rice, wheat, maize, sorghum and soybean.
* States: major states only.

**System.** The frozen v2.3 release, unchanged.

| Measure | 2023-24 | 2024-25 | Pooled (95% CI) | 2018–2022 benchmark |
|---|---|---|---|---|
| M6-H R² % | 94.99 | 94.31 | 94.67 | 96.59 |
| M6-H MAPE % | 10.85 | 11.48 | 11.17 | 11.28 |
| 3-year-mean MAPE % (M2) | 10.85 | 11.87 | 11.36 | — |
| Persistence MAPE % (M1) | 11.78 | 13.53 | 12.65 | — |
| Interval coverage % | 83.3 | 84.8 | 84.1 | 86.08 |
| Verifier AUROC | 83.9 | 77.2 | 79.6 (70.2–88.9) | 73.46 |
| Coverage (ACCEPT) % | 86.4 | 83.3 | 84.8 (75.0–92.9) | 79.7 |
| False acceptance % | 75.0 (3/4) | 57.1 (4/7) | 63.6 (25.0–90.9) | 52.0 |
| False rejection % | 3.8 | 3.8 | 3.8 (0.8–8.1) | 2.53 |
| Accepted-subset MAPE % (all-record MAPE 11.17) | 10.05 | 8.06 | 9.08 | 8.99 |
| Genuine official yields as claims: FLAG % | | | 0.76 | 2.65 |
| Injected entry errors: FLAG / ACCEPT % | | | 91.1 / 0.0 | 88.3 / 0.22 |

**Reading.**
* The frozen predictor, interval, verifier and claim mode **held up on unseen 2023–2025 data**. Prediction error, interval coverage and entry-error detection are within the range previously reported.
* The verification estimates are **very imprecise** (11 unreliable cases). The AUROC point estimate is higher than on 2018–2022, but its CI overlaps both earlier values, so no improvement is claimed.
* On this subset M6-H is not more accurate than the 3-year mean (MAPE 11.17 vs 11.36).
* This is a limited, real independent test:
  * major states only;
  * five crops;
  * series chosen because they agree with the panel, so smoother series may be over-represented.
* The script's docstring expected 2024 records to lack district expectations. In fact the frozen code takes the latest district records ≤ 2022 for both years (84.8% of records have one).

## 5. Other investigations

* **Weather and soil evidence for the agents and verifier.**
  * The verified IMD gridded weather (complete through 2023) adds nothing (E1, E2).
  * At state level, yield shocks are uncorrelated with seasonal rainfall departure (r = 0.02 development, 0.00 benchmark) and with heat-day anomalies (r = −0.08 / −0.01): `diag_weather_vs_shocks.csv`.
  * SoilGrids is static per state and cannot explain year-to-year errors.
  * The finding that weather, soil and crop-requirement agents carry no measurable signal about errors is now confirmed with complete, verified weather.
* **Genuine reporting discrepancies vs synthetic entry errors.**
  * 34 of 462 overlapping 2018–2022 records differ by more than 15% between the two official sources (DES district aggregate vs UPAg).
  * The claim mode accepted 20, reviewed 12 and flagged 2 of the DES values (`official_source_discrepancies.csv`).
  * Most are persistent series-level differences (for example Bihar Rabi maize, about 7.4 vs 4.5 t/ha, every year). A history-based verifier cannot detect a definition difference that is consistent over time; it detects abrupt entry errors (91% flagged).
  * **Real-world anomaly detection is therefore NOT claimed.**
* **Base-paper MAE.** Five further hypotheses (H7–H11) were tested:
  * training-set MAE;
  * test fractions 0.10–0.30;
  * de-duplication (0 exact duplicates);
  * unscaled inputs;
  * label-encoded crop.

  None brings ours/paper close to 1 for all models (ratios 0.57–17.7). Combined with H1–H6, the discrepancy remains **UNVERIFIED**: `base_paper_mae_extra.csv`.
* **Cross-predictor verification.** Already resolved in the release documents: only the v1 engine was evaluated on two GBR predictors (2012–14). No new predictor was trained here, and no model-agnostic claim is made.
* **Thresholds needing agronomist review:** listed in `docs/final/LIMITATION_RESOLUTION_MATRIX.md` (L-7). No expert approval is claimed.

## 6. Decision

* **Replace v2.3?** No. The final candidate is v2.3 itself.
* **Critical defects?** None found. The frozen system reproduces, all tests pass, and the leakage guards hold.
* **Manuscript preparation can begin.** Development of the predictor and verifier is closed.

**Report map:**

| Report | Content |
|---|---|
| `docs/verification_v2.3/VERIFICATION_PERFORMANCE_BOTTLENECK_REPORT.md` | Root causes |
| `docs/final/LIMITATION_RESOLUTION_MATRIX.md` | Every limitation and its status |
| `docs/final/V23_VS_FINAL_COMPARISON.md` | Confidence intervals and regression protection |
| `docs/final/FINAL_DATASET_VERIFICATION.md` | Data |
| `docs/final/FINAL_SUPPORTED_RESEARCH_CLAIMS.md` | Updated claims |
| `docs/final/FINAL_PROJECT_COMPLETION_REPORT.md` | Completion and readiness |

**Reproduce:**

```
python scripts/39_imd_gridded_features.py
python scripts/40_final_verifier_validation.py   # about 9 minutes
python scripts/41_base_paper_mae_extra.py
python scripts/42_upag_compatibility.py
python scripts/43_independent_2023_2024.py       # one-time test; refuses to run if frozen files changed
python -m pytest -q                              # 190 tests
```

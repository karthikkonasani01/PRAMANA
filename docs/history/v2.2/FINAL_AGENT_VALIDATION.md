# Final agent validation (v2.2, Task 6)

**Evidence**
* `reports/AGRONOMIC_THRESHOLD_REGISTER_v22.csv`: the v2.1 register plus a `v2_2_treatment` column for all 18 weak thresholds.
* `scripts/24_v22_sensitivity.py` → `reports/tables/v22/sensitivity_rules.csv`.
* Tests in `tests/test_v22.py`.

## 1. Heat thresholds vs monthly-extreme temperature

| Issue | Correction in v2.2 |
|---|---|
| The literature thresholds (wheat 34 °C, rice 35 °C, …) refer to daily or hourly maximum temperature, or degree-days, at a growth stage. The only temperature input was NASA POWER's Feb–Mar mean of **monthly-extreme** Tmax, so 62% of Rabi wheat state-years "exceeded" 34 °C. Five of the eight crop thresholds are not supported by their sources (AGR-035, -037, -038, -039, -040). | No genuine daily temperature could be obtained (IMD gridded and NASA daily were both blocked; `docs/final/FINAL_DATASET_VERIFICATION.md`). **The heat check is now advisory**: severity INFO, weight 0, never changes the agent score or the decision (`heat_advisory_only`). Flag renamed `TERMINAL_HEAT_ADVISORY`. In the primary configuration NASA Tmax is excluded, so the check is also inactive. |
| The frost check compares the ECOCROP early-growth killing temperature with a Dec–Feb monthly minimum (AGR-016, -020, -032, partly supported) | Inactive in v2.2 (NASA excluded). Re-enabling needs a stage-specific minimum. |
| ECOCROP season-temperature veto | Inactive in v2.2 (NASA excluded). v2.1's established-cultivation demotion is kept for the v2.1 configuration. |

The v2.1 configuration keeps its behaviour (`heat_advisory_only` defaults to off for saved v2.1 models), so v2.1 results still reproduce (`REPRODUCIBILITY_GUIDE.md`).

## 2. Sensitivity of the rule constants

**Setup**
* Development years 2014–2017: 761 model predictions, 761 genuine official yields as claims, 699 injected entry errors.
* One constant varied at a time; the Historical agent re-run; the v2.2 engine re-scored with each year's thresholds.
* The error-risk model is held fixed. Its `hist_abs_z` input keeps the default sigma floor, so this isolates the rule constants.

| Setting | Accept % | Flag % | False rejection | FLAG recall | Genuine claims flagged | Genuine claims reviewed | Entry errors accepted | Entry errors flagged |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Default** (envelope 2.5× / 0.25×, \|z\| 3.5, σ floor 0.06, ceiling ×1, min confidence 0.3, claim gate on) | 61.5 | 11.7 | 7.2% | 25.6% | 4.3% | 52.3% | 0.1% | 85.8% |
| Envelope upper 2.0 / 3.0 | 61.5 | 11.7 | 7.2% | 25.6% | 4.5 / 4.2% | 52.2 / 52.4% | 0.1% | 87.0 / 85.6% |
| Envelope lower 0.20 / 0.33 | 61.5 | 11.7 | 7.2% | 25.6% | 4.3% | 52.3% | 0.1% | 85.8% |
| Trend \|z\| warning 3.0 / 4.0 / 5.0 | 61.5 | 11.7 | 7.2% | 25.6% | 4.3% | 52.3–52.4% | 0.1% | 85.8% |
| Sigma floor 0.04 / 0.10 | 61.5 | 11.7 | 7.2% | 25.6% | 4.3% | 52.3–52.4% | 0.1% | 85.8% |
| Yield ceiling ×0.9 / ×1.1 | 61.5 | 11.7 | 7.2% | 25.6% | 4.5 / 4.3% | 52.2 / 52.3% | 0.1% | 86.1 / 85.6% |
| Minimum historical confidence 0.2 / 0.5 | 61.5 / 60.3 | 11.7 / 11.2 | 7.2% | 25.6 / 23.9% | 4.3% | 52.3 / 53.1% | 0.1% | 85.8% |
| Claim gate off | 61.5 | 11.7 | 7.2% | 25.6% | 4.3% | 52.3% | 0.1% | 85.8% |

**Findings**
* **Decisions on model predictions do not depend on the Historical constants within these ranges.** The prediction sits close to its own history, so the trend warnings and envelope vetoes rarely fire on it.
* **Claims are only slightly sensitive.** Envelope and ceiling factors move genuine claims flagged by ≤ 0.2 points and entry errors flagged by ≤ 1.2 points.
* **The claim gate is redundant in v2.2.** Every case it would block is already blocked by the claim-risk check. It is kept as a harmless safeguard.
* **False rejection was 7.2% in 2014–2017**, above the 5% target. The 2015 drought year accounts for most of it.

## 3. Adverse conditions are not proof of an unreliable low yield

* **Model predictions.** For M6-H (no weather input) the Weather agent no longer checks a "weather response". It shows an INFO note that the season was stressful and that the prediction does not reflect it, with score 1 and weight 0 (test `test_stressful_season_is_not_evidence_against_the_prediction`).
* **Claims.**
  * A **low** claimed yield in a drought is never penalised.
  * Only a claim **≥ 25% above** expectation in a stressful season lowers the Weather score, and on its own that is never a veto.
  * The bumper-claim-in-drought preset gets REVIEW ("claimed value outside the calibrated interval"), not FLAG.

## 4. Observed, reported, estimated and missing

Every single-case result now carries `input_provenance`, one entry per input. The web app shows the missing items in its "Missing or weak evidence" list. Categories:

| Category | Values used |
|---|---|
| Official record | The dataset's official (reported) yield and its history |
| Observed | IMD rainfall for that state, season and year |
| Estimated | The model prediction and interval, history computed from earlier official yields, the district expectation |
| User supplied | A claimed yield, a soil test |
| Missing | No value. Never an average of other years. Without history, a crop average is used only as a model placeholder and is labelled "not evidence". |

**Changed behaviour.** v2.1 filled missing inputs with all-year state averages (`_complete_case_v1`). That code is kept only for the v2.1 configuration.

## 5. Agent contribution

These are the v2.1 ablations, still valid because v2.2 removes the inputs they relied on.

| Agent | Effect on ranking of real errors | Role in v2.2 |
|---|---|---|
| Historical | The strongest single verifier (dev AUROC 73.5; final 67.9) | Core evidence, claim gate, envelope veto |
| Crop Requirement | No signal on real errors | Yield-ceiling veto; season check; advisory heat |
| Weather | No signal (v2.1 ablation) | Rainfall evidence and explanation; missing in 2018+ |
| Soil | No signal | User soil tests only (impossible values → veto) |
| Yield Prediction | Interval and OOD feed the risk model | Calibrated interval; "not calibrated" warning |

## 6. Status

| Item | Status |
|---|---|
| Heat mismatch corrected (advisory) | **PASS** (downgraded, not repaired: no daily data) |
| All weak thresholds inspected | **PASS** (18 of 18 have a documented v2.2 treatment) |
| Sensitivity: envelope, z, sigma floor, claim gate, ceilings, minimum evidence | **PASS** (risk-model input held fixed: limitation) |
| Adverse conditions not treated as proof | **PASS** |
| Provenance in explanations | **PASS** |
| Expert agronomic review | **BLOCKED** (no expert available in this work) |

# Updated project completion report (after v2.3 verification work)

**Basis**
* Same weighted rubric as `docs/final/FINAL_PROJECT_COMPLETION_REPORT.md` (v2.2: 91.25%).
* Only the milestones touched by v2.3 are re-scored, and only on executed evidence.

## 1. What v2.3 changed and showed

| Evidence | Finding |
|---|---|
| Root cause (`docs/verification_v2.3/VERIFICATION_ROOT_CAUSE_REPORT.md`) | The v2.2 failure was a **calibration and threshold failure under missing rainfall**, not a ranking failure. Removing rainfall lowered every development risk (mean 13.6% → 4.7%). |
| Development comparison (`docs/verification_v2.3/VERIFICATION_MODEL_COMPARISON.md`) | With rainfall observed, no candidate beats v2.2 (V3: AUROC −0.19, CI −1.6 to 1.2). Under the reproduced failure (S1b), the selected V3 cuts false acceptance from 55.5% to 43.5%. |
| Calibration (`docs/verification_v2.3/VERIFICATION_CALIBRATION_REPORT.md`) | Platt on out-of-fold data: development ECE 0.019; good by crop and evidence pattern; poor for single shock years |
| 2018–2022, previously seen (`docs/verification_v2.3/V2_2_VS_V2_3_VERIFICATION_RESULTS.md`) | False acceptance 70.7% → 52.0% (CI of the difference −28.3 to −9.3); non-acceptance recall 29.3% → 48.0%; coverage 79.7%; FR 2.5%; AUROC unchanged (73.5 vs 74.1) |
| Claimed values | 100% identical decisions; predictor bit-identical |
| Tests (`docs/verification_v2.3/VERIFICATION_TEST_REPORT.md`) | 177/177; browser E2E covers all three decisions; v2.3 refit and the v2.2 final test both reproduce |

## 2. Adoption decision (stopping criterion §13)

**v2.3 is ADOPTED as the model-prediction verifier.**

**Evidence for a meaningful improvement**
* It removes a demonstrated failure mechanism by construction: missing rainfall can no longer lower the risk.
* Its risk is an out-of-fold-calibrated probability.
* On the 2018–2022 benchmark it significantly reduces false acceptance and raises non-acceptance recall, while keeping 80% coverage and ≤ 5% false rejection.
* Claimed-value verification and the predictor are unchanged.

**Limits of that evidence**
* **The ranking did not improve.**
* **Four of the eight engineering objectives were not met:** AUROC ≥ 80, false acceptance ≤ 40%, non-acceptance recall ≥ 60%, FLAG recall ≥ 30%.
* **The 2018–2022 improvement is on a previously seen period.** No untouched period exists, so external confirmation is still missing.

## 3. Re-scored milestones

| Milestone (weight) | v2.2 | v2.3 | Reason |
|---|---:|---:|---|
| Verification engine (10%) | 0.85 | **0.90** | The known failure is diagnosed and fixed with evidence: FA −18.6 points (significant), calibrated and robust risk, claims preserved. Not higher: no ranking gain, objectives partly unmet, no untouched confirmation. |
| Comparative evaluation and robustness (15%) | 0.95 | 0.95 | Thorough evidence-removal and matched comparisons were added, but the benchmark is previously seen. Unchanged. |
| Dashboard and website (5%) | 0.95 | 0.95 | Risk label updated; E2E passes; Windows still BLOCKED |
| Research paper and documentation (5%) | 0.80 | 0.80 | Six new reports; manuscript still excluded by instruction |
| All other milestones | — | unchanged | Outside the v2.3 scope |

| Milestone | Weight | Score | Weighted |
|---|---:|---:|---:|
| Base paper study | 5 | 0.95 | 4.75 |
| Dataset collection and verification | 15 | 0.90 | 13.50 |
| Preprocessing and integration | 10 | 0.95 | 9.50 |
| Base paper reproduction | 10 | 0.90 | 9.00 |
| Enhanced ML model | 10 | 0.95 | 9.50 |
| Agronomic agents | 15 | 0.90 | 13.50 |
| **Verification engine** | 10 | **0.90** | **9.00** |
| Comparative evaluation and robustness | 15 | 0.95 | 14.25 |
| Dashboard and website | 5 | 0.95 | 4.75 |
| Research paper and documentation | 5 | 0.80 | 4.00 |
| **Total** | 100 | | **91.75%** (v2.2: 91.25%) |

## 4. Status of mandatory items touched by v2.3

| Item | Status |
|---|---|
| v2.2 preserved; separate branch | **PASS** (branch `v2.3-verification`; v2.2 tags unchanged; v2.2 final test reproduces from its tag) |
| Predictor and its outputs unchanged | **PASS** (bit-identical) |
| Root-cause analysis with ranking / calibration / threshold separated | **PASS** |
| Candidates V0–V6 compared on identical predictions with temporal validation | **PASS** |
| Missing-evidence experiments (rain, soil, weather, history, multiple, whole fold) | **PASS** (with the documented C2 → S1 amendment) |
| Calibration compared (uncalibrated / Platt / isotonic; by crop, year, pattern) | **PASS** |
| Thresholds from development risk-coverage, not from 2018–22 | **PASS** |
| Paired CIs, confusion matrices, matched comparisons | **PASS** |
| Claim verification not degraded | **PASS** (100% identical) |
| Tests: existing + new regression tests | **PASS** (177/177) |
| Untouched external confirmation | **BLOCKED** (no untouched period) |
| Windows PC | **BLOCKED** |

## 5. Verdict

**RESEARCH VALIDATED.** This is unchanged; not PAPER READY.

**Remaining limitations**
1. **The ranking of real prediction errors is still about 73–78 AUROC.** Sudden single-season yield shocks are not predictable from the available evidence.
2. **v2.3 has no independent confirmation** on an unseen period.
3. **Single-year calibration** varies with shocks; in 2018–22 the risk is conservative.
4. **Windows run:** still pending.

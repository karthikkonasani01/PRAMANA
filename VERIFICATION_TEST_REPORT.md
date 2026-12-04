# Verification test report (v2.3)

**Environment:** Python 3.11.9 with `requirements-lock.txt` (`scripts/check_environment.py`: all packages match; all models, including `pramana_v23.joblib`, load with version checks).

## 1. Automated tests: 177 passed, 0 failed

| Suite | Tests | Result |
|---|---:|---|
| Existing v2.2 suite | 160 | All pass. None removed or weakened. Two API version checks extended from `== "2.2"` to `in ("2.2", "2.3")` with the same assertions. |
| `test_serialization.py`, new parametrised cases for `pramana_v23.joblib` | 2 | Pass |
| **`test_v23.py`** (new) | 15 | Pass |

### `test_v23.py` coverage

| Required regression test | Test |
|---|---|
| Complete evidence | `test_complete_evidence_pattern_is_a_calibrated_probability` |
| Systematically missing rainfall | `test_systematically_missing_rainfall_does_not_change_risk`. v2.3 risk identical with and without rainfall; v2.2 risk drops by more than 40%. |
| Missing historical evidence | `test_missing_history_abstains`, `test_no_history_cases_never_flagged_without_veto` |
| Unsupported evidence patterns | `test_unsupported_pattern_is_labelled_not_gated`: labelled "risk score", decision not gated; the optional V6 gating is tested too |
| Correct probability interpretation | `test_risk_is_an_unconditional_probability` (mean risk within 3 points of the 2014–2017 event rate); `test_features_never_use_the_actual_yield` |
| Low-risk acceptance / intermediate review / high-risk flag / threshold boundaries | `test_threshold_boundaries_low_intermediate_high`: risk = τ_accept → ACCEPT; τ_accept + 1e-4 → REVIEW; τ_flag − 1e-4 → REVIEW; τ_flag → FLAG |
| Critical agronomic vetoes | `test_critical_veto_flags_even_at_low_risk` |
| Preservation of claim verification | `test_claim_verification_preserved` (2018–22 claims, entry errors and no-history cases identical to v2.2); `test_claims_are_passed_through_from_v22` |
| Predictor unchanged | `test_prediction_model_unchanged` (predictions and intervals bit-identical to v2.2) |
| API integration | `test_api_single_case_uses_v23` |
| Configuration sanity | `test_thresholds_ordered`, `test_availability_pattern_labels` |

## 2. Reproducibility checks

| Check | Result |
|---|---|
| `run_all.py --only 34`: refit of the frozen verifier | `engine_v23.yaml` byte-identical to the frozen configuration |
| `FREEZE_v23.json`: 17 hashed files | All match |
| `run_all.py --only 26`: v2.2 final test on this branch | Shared files changed on this branch, so the test is re-run from tag `v2.2-final-test` in a git worktree. **All tables identical** to the committed v2.2 results (difference 0.0). |
| Predictor outputs v2.2 vs v2.3 | Identical (1,065 records, difference 0.0) |

## 3. Browser end-to-end test (Playwright, Chromium, API serving v2.3)

| Case | API decision | Page badge | Pass |
|---|---|---|---|
| Arunachal Pradesh rice 2013 | ACCEPT | ACCEPT | ✓ |
| Karnataka sweet potato 2013 | REVIEW (v2.2: FLAG) | REVIEW | ✓ |
| Jammu & Kashmir potato, Kharif 2014 | REVIEW (no local history) | REVIEW | ✓ |
| Punjab wheat 2013, claim 45 t/ha | FLAG (Part A veto) | FLAG | ✓ |

All three decisions are covered; 0 JavaScript errors. The results page and classic dashboard load. Screenshots: `reports/screenshots/`.

## 4. Runtime and memory

| Measure | v2.3 | v2.2 |
|---|---:|---:|
| Model load | 1.14 s | 1.19 s |
| Single-case verification (60 cases), median / p95 | 74 ms / 114 ms | 53 ms / 76 ms |
| Engine scoring per case (batch of 1,020) | 0.017 ms | 0.006 ms |
| Peak memory | 186 MB | 186 MB |

**Why single cases are slower:** v2.3 also evaluates the v2.2 engine, for claims and vetoes.

## 5. Not tested

| Item | Status |
|---|---|
| Windows PC | **BLOCKED** (not connected in this session) |
| A genuinely untouched evaluation period | **Not available**, so the 2018–2022 results are a previously seen benchmark |

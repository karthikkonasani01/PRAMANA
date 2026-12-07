# Final test and reproducibility report (v2.3 research release)

**Environment (executed 2026-12-05):**
* Linux x86-64, Python 3.11.9.
* Pins from `requirements-lock.txt`: numpy 2.4.6, pandas 3.1.1, scikit-learn 1.9.1, joblib 1.6.0.
* `scripts/check_environment.py`: packages match the lock; all 9 model files load with version and checksum checks.

## 1. Automated tests: 182 passed, 0 failed

| Suite | Tests |
|---|---:|
| v2.2 suite (data, leakage, agents, engines, API, determinism, serialization, v2.2 panel / engine) | 160 |
| Serialization cases for `pramana_v23.joblib` | 2 |
| `tests/test_v23.py`: v2.3 verifier boundaries, missing rainfall, missing history, unsupported patterns, probability interpretation, vetoes, claim preservation, predictor unchanged | 15 |
| `tests/test_release_v23.py`: release fixes (table below) | 5 |

| Release test | What it checks |
|---|---|
| `test_claim_risk_is_never_labelled_a_calibrated_probability` | All 1,934 saved claims and entry errors: `risk_is_calibrated_probability` false, `risk_type` = plausibility score, decisions identical to v2.2 |
| `test_prediction_risk_labels` | 917 calibrated / 103 risk-score labels; 23 unsupported-pattern accepts (documented) |
| `test_prediction_decisions_unchanged_by_release_fix` | Current engine = frozen benchmark decisions (1,020) |
| `test_submitted_value_equal_to_prediction_is_a_claim` | A submitted value equal to the prediction is decided by the claim rule, identical to a value 1e-6 away |
| `test_explicit_claim_flag_in_batch_tables` | Batch tables honour `candidate_is_claim` |

No existing test was removed or weakened. In the v2.3 work, two API tests' version checks were widened from `"2.2"` to `("2.2", "2.3")` with identical assertions.

## 2. Reproduction of results (existing stage scripts)

| Stage | Command | Result |
|---|---|---|
| 26: v2.2 final test 2018–2022 | `python run_all.py --only 26` | Frozen v2.2 code changed on this branch, so it re-runs from tag `v2.2-final-test` in a git worktree. **All tables identical** (difference 0.0). |
| 30–33: v2.3 root cause, candidates, stress test, selection | `--only 30 31 32 33` | Re-run; content identical to the committed tables (only gzip bytes and timing columns differ) |
| 34: v2.3 verifier refit | `--only 34` | `engine_v23.yaml` (coefficients, Platt, thresholds) **byte-identical** to the frozen configuration |
| 35: v2.3 benchmark | `--only 35` | Frozen v2.3 code changed (release fixes), so it re-runs from tag `v2.3-freeze-2` in a worktree: **all tables identical** (timing columns excluded). The current engine gives **identical** prediction decisions (1,020) and claim decisions (2,954, incl. no-history). |
| 36: figures | `--only 36` | Regenerated, unchanged |
| 37: release audit | `--only 37` | **30 / 30 checks pass**: every quoted figure re-computed from case files; predictor outputs, thresholds, Platt parameters, frozen model files, tags and both freeze records confirmed |

### Confirmations

| Item | Result |
|---|---|
| Predictor output unchanged | v2.2 and v2.3 predictions and intervals identical (1,065 records) |
| Risk classifier and calibration reproduce | Refit byte-identical; an external review also reconstructed them |
| Thresholds unchanged | τ_accept 0.19178, τ_flag 0.26859; v2.2 claim settings unchanged |
| Submitted-yield decisions unchanged | 100% identical to v2.2 |
| New corrections | Covered by 5 regression tests |

## 3. Frozen files and changes after the freezes

**Freeze records preserved**

| Record | Content |
|---|---|
| `FREEZE_v22.json`, tags `v2.2-freeze` / `v2.2-final-test` | v2.2 |
| `reports/tables/v23_regression/FREEZE_v23_first_attempt.json`, tag `v2.3-freeze` | First v2.3 freeze (implemented the rejected V6) |
| `FREEZE_v23.json` with its amendment record, tag `v2.3-freeze-2` | Corrected v2.3 freeze |
| `FREEZE_release_v23.json`, tag `v2.3-release` | Final release hashes |

**Changed after `v2.3-freeze-2`** (release work; no model, threshold or decision change)

| File | Change |
|---|---|
| `pramana/engine/v23.py` | Claim risk labelled a plausibility score; `risk_type`; explicit `candidate_is_claim` for a submitted value equal to the prediction |
| `pramana/pipeline.py` | Passes `candidate_is_claim`; claim wording in the API output |
| `frontend/app.js`, `frontend/i18n.js` | Label "plausibility score for the submitted value" |
| `run_all.py` | Stage 35 worktree fallback; stages 37–38 |
| `scripts/13_write_reports.py` | Writes the v2.1 results to `reports/PAPER_READY_RESULTS_v21_superseded.md` |

**New:** scripts 37–38, `tests/test_release_v23.py`, release documents, four verified references.

**Unchanged** (hash-checked by the audit): `models/pramana_v23.joblib`, `models/engine_v23.yaml`, `models/pramana_v22.joblib`, `models/engine_v22.yaml`, all datasets.

## 4. Not executed

| Item | Status | Reason |
|---|---|---|
| Team's Windows PC | **BLOCKED** | No device connected in any session; the remote-device bridge reported "not connected" at every attempt |
| Browser E2E in this release step | Not re-run | Frontend changed only a label string for submitted values. Last run (v2.3, 2026-12-05) passed with all three decisions. |
| Untouched v2.3 evaluation | **BLOCKED** | No compatible data after 2022 |

## 5. Commands for the Windows PC

```bat
:: Python 3.11 (3.11.9 used)
git clone -b release-v2.3 PRAMANA_PROJECT_history.bundle PRAMANA_PROJECT
cd PRAMANA_PROJECT
py -3.11 -m venv .venv && .venv\Scripts\activate
pip install -r requirements-lock.txt
python scripts\check_environment.py
pytest -q                                     :: expect 182 passed
python scripts\12a_extract_external.py --download
python run_all.py --only 26 34 35 37          :: v2.2 final test, v2.3 refit, benchmark, release audit
python run_all.py --smoke
start uvicorn pramana.api.app:app --port 8765    :: web app; then, in the same folder:
python tests\e2e\browser_e2e.py --base http://127.0.0.1:8765   :: needs: pip install playwright && playwright install chromium
```

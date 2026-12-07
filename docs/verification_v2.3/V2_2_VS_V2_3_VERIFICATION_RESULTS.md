# v2.2 vs v2.3: model-prediction verification

**Status of the 2018–2022 numbers.** 2018–2022 was the v2.2 final test, and its v2.2 results were inspected before v2.3 was designed. **It is a previously seen regression benchmark, not an untouched test.** No newer compatible data exist. The v2.3 improvement is therefore supported by retrospective temporal validation plus this benchmark, **not by independently confirmed external performance.**

**Protocol and sources**
* The v2.3 verifier was selected on development data (≤ 2017) and frozen before the benchmark was scored (`FREEZE_v23.json`, tags `v2.3-freeze` and `v2.3-freeze-2`; see §6).
* All methods score the **same 1,020 saved M6-H predictions**. Nothing was refitted on 2018–2022.
* Case-level results: `reports/tables/v23_regression/cases_model_predictions.csv.gz`.

## 1. Before vs after (2018–2022, 75 unreliable predictions)

| Metric | v2.2 | **v2.3** | Paired difference, 95% CI (state-year bootstrap) | Objective |
|---|---:|---:|---|---|
| AUROC | 74.12 | 73.46 | −0.68 (−2.23 to 0.68) | ≥ 80: **not met** |
| AUPRC | 22.46 | 24.03 | | |
| Brier / log loss | 0.0655 / 0.2627 | 0.0652 / 0.2483 | | |
| ECE (mean risk; observed 7.35%) | 0.042 (3.2%) | 0.046 (12.0%) | | |
| **False acceptance** | 70.67% | **52.00%** | **−18.6 (−28.3 to −9.3)** | ≤ 40%: improved, **not met** |
| **Non-acceptance recall** (FLAG or REVIEW) | 29.33% | **48.00%** | **+18.6 (+9.3 to +28.3)** | ≥ 60%: improved, **not met** |
| FLAG recall | 6.67% | 10.67% | | ≥ 30%: **not met** |
| FLAG precision / F1 | 45.5% / 11.6% | 20.5% / 14.0% | | |
| False rejection | 0.51% | 2.53% | +2.0 (+1.2 to +3.0) | ≤ 5%: **met** |
| Unreliable among accepted | 6.02% | **4.80%** | | ≤ 10%: **met** |
| Acceptance coverage | 86.27% | 79.71% | −6.5 (−8.3 to −4.9) | ≥ 60%: **met** |
| REVIEW / FLAG rate | 12.65% / 1.08% | 16.47% / 3.82% | | |
| Accepted MAPE (all 11.28%) | 9.86% | **8.99%** | | |
| Risk-coverage AURC | 3.64% | **3.50%** | | |
| Engine scoring time per case | 0.006 ms | 0.017 ms | | |

**Matched comparisons on the same predictions**

| Operating point | v2.2 | v2.3 |
|---|---|---|
| Matched coverage 86.3%: false acceptance | 58.7% | 58.7% |
| Matched coverage 86.3%: accepted MAPE | 9.80% | **9.02%** |
| Matched coverage 69%: false acceptance | **34.7%** | 37.3% |
| Matched coverage 69%: accepted MAPE | **7.39%** | 7.58% |
| Matched false rejection 5%: FLAG recall / precision | **30.7%** / 23.2% | 26.7% / 22.7% |

**Reading the result.**
* **The gain comes from the operating point.** v2.3 now sits where the ranking was always able to go, because its risk is no longer pulled down by missing rainfall and its threshold is set by a false-acceptance target.
* **Ranking is not better.** At equal coverage, v2.2's ranking is equal or slightly better.
* **Against the conformal-only check (V2), the ranking difference is not significant:** AUROC +3.8 (CI −1.8 to 10.1), false acceptance −1.4 (CI −8.3 to 4.9). v2.3 does have lower false rejection (−2.2, CI −3.5 to −0.9).

## 2. Confusion matrices (label × decision, counts)

| | v2.2: ACCEPT / REVIEW / FLAG | v2.3: ACCEPT / REVIEW / FLAG |
|---|---|---|
| Reliable (789) | 698 / 87 / 4 | 667 / 102 / 20 |
| Borderline (156) | 129 / 25 / 2 | 107 / 38 / 11 |
| Unreliable (75) | **53** / 17 / 5 | **39** / 28 / 8 |

Figure: `reports/figures/v23/confusion_matrices.png`. All candidates: `reports/tables/v23_regression/confusion_matrices.csv`.

## 3. All candidates on the benchmark

Deployment versions: fitted on 2004–2017, calibrated on 2014–2017.

| | AUROC | False acc. | Non-acc. recall | FLAG recall | False rej. | Accept % | Unrel. among acc. | MAPE acc. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| V0 v2.2 | 74.12 | 70.7% | 29.3% | 6.7% | 0.51% | 86.3 | 6.0% | 9.86% |
| V1 Historical only | 67.89 | 45.3% | 54.7% | 14.7% | 4.31% | 72.4 | 4.6% | 8.90% |
| V2 Conformal only | 69.58 | 53.3% | 46.7% | 17.3% | 4.69% | 79.8 | 4.9% | 8.83% |
| **V3 = v2.3** | 73.46 | 52.0% | 48.0% | 10.7% | 2.53% | 79.7 | 4.8% | 8.99% |
| V4 missingness-aware | 73.28 | 56.0% | 44.0% | 10.7% | 2.66% | 80.1 | 5.1% | 9.11% |
| V5 gradient boosting | 71.96 | 56.0% | 44.0% | 13.3% | 2.92% | 77.6 | 5.3% | 9.05% |
| V6 (V3 + abstention) | 73.46 | 49.3% | 50.7% | 6.7% | 1.65% | 77.5 | 4.7% | 8.94% |

**These rows were not used to choose.** Choosing among them now would be selection on a seen period.

* **The simple scores reach comparable or lower false acceptance on 2018–22,** but only by accepting less (V1: 72%) or with higher false rejection (V1 4.3%, V2 4.7%).
* **On development they were clearly worse:** AUROC 73.1 and 67.1 against 78.4 for V3.

## 4. Claimed values and other tasks: unchanged

v2.3 decides claimed values with the frozen v2.2 engine. Regression test on the saved 2018–2022 cases:

| Task | n | Identical to v2.2 | v2.3 accept / review / flag |
|---|---:|---:|---|
| Genuine official yields (claims) | 1,020 | **100%** | 70.10 / 27.25 / **2.65** |
| Injected entry errors | 914 | **100%** | **0.22** / 11.49 / **88.29** |
| No local history | 1,020 | **100%** | 0 / 100 / 0 |

**The prediction model is unchanged.** M6-H predictions and intervals from `pramana_v23.joblib` equal those of `pramana_v22.joblib` (max difference 0.0, 1,065 records). R² 96.59%, MAPE 11.28%, MAE 0.509, RMSE 1.188 are preserved.

## 5. Final verifier configuration (`models/engine_v23.yaml`)

**Model**
* Logistic regression, binary target APE > 30%, C = 0.1, trained on 2,485 development cases (2004–2017).
* Inputs: 15 weather-independent features + crop. No rainfall, NASA or soil input.
* Platt calibration: a = 0.667, b = −0.445, from 761 out-of-fold cases of 2014–2017 (117 unreliable).

**Thresholds**

| Threshold | Value | Rule |
|---|---|---|
| τ_accept | 0.192 | Out-of-fold false acceptance ≤ 40% |
| τ_flag | 0.269 | Out-of-fold false rejection ≤ 5% |

**Decision rule**
* **ACCEPT:** risk ≤ τ_accept, sufficient evidence (≥ 1 record, Historical confidence ≥ 0.3, OOD < 1, calibrated interval) and no Historical warning.
* **FLAG:** risk ≥ τ_flag with local history, or any Part A veto.
* **REVIEW:** otherwise.

**Labelling and claims**
* Supported (calibrated) evidence pattern: full history only. Other patterns show a "risk score".
* Claims and vetoes: the frozen v2.2 engine.

## 6. Disclosures

1. **Selection rule amended.** The test condition C2 could not reproduce the failure, so its reference was replaced by stress test S1b before selection (`reports/tables/v23/selection_amended.json`).
2. **First freeze contained an implementation deviation.** It gated decisions on supported patterns, which is V6, rejected in development. The benchmark showed the engine row equal to V6. The engine was fixed to the selected V3 and frozen again; the first-run outputs are kept in `reports/tables/v23_regression/first_freeze_run/`. **The fix made the benchmark slightly worse** (false acceptance 49.3% → 52.0%).
3. **The ≥ 80% AUROC, ≤ 40% false acceptance, ≥ 60% non-acceptance recall and ≥ 30% FLAG recall objectives were not met.**

## 7. Changed files (v2.2-dev → v2.3-verification)

**New**
* `pramana/engine/v23.py`
* `scripts/30_v23_root_cause.py` … `36_v23_figures.py`
* `tests/test_v23.py` (15 tests)
* `models/pramana_v23.joblib` (+ `.env.json`), `models/engine_v23.yaml`
* `FREEZE_v23.json`
* Reports: `VERIFICATION_*.md`, `docs/verification_v2.3/V2_2_VS_V2_3_VERIFICATION_RESULTS.md`, `docs/history/UPDATED_PROJECT_COMPLETION_REPORT.md`
* `reports/tables/v23/`, `reports/tables/v23_regression/`, `reports/figures/v23/`

**Modified**

| File | Change |
|---|---|
| `pramana/pipeline.py` | `_verify_v23`; dispatch to it when `engine_v23` exists |
| `pramana/api/app.py` | Model preference and v2.3 provenance |
| `frontend/app.js`, `frontend/i18n.js` | "Risk score" label when the risk is not a calibrated probability |
| `tests/test_api.py` | Two version checks now accept "2.3", with the same assertions |
| `run_all.py` | Stages 30–36 |
| `.gitignore` | Backup folder |

**Regenerated:** screenshots of the browser test.

**Unchanged:** the predictor, interval, agents, data, preprocessing and claim check.

## 8. Reproduction

```bash
git checkout v2.3-verification
pip install -r requirements-lock.txt && python scripts/check_environment.py
python run_all.py --only 30 31 32 33 34 35 36    # stage 34 refits and compares with the freeze
pytest -q                                         # 177 tests
python run_all.py --only 26                       # v2.2 final test, re-run from tag v2.2-final-test in a git worktree
```

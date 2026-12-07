# PRAMANA v2 — Development log

Each entry records what was done, the files changed, the commands run and the actual results.

## Phase 0 — Preservation and baseline (2026-12-01)

**Project state**
* The team's PC was not reachable (`device not connected to the bridge`), so it could not be checked for changes made after 2026-11-28.
* Work starts from the 2026-11-28 snapshot (after the 3D web-app merge) plus `docs/history/PROJECT_AUDIT_REPORT.md`.
* A git repository was created inside the project: commit `v1 baseline`, tag `v1-2026-11-28`.
* Text files were normalised to LF line endings; raw data was left untouched.

**Environment**
* The locked environment was recreated with `uv`: Python 3.11.9, numpy 2.4.6, pandas 3.1.1, scikit-learn 1.9.1, i.e. `requirements-lock.txt`, at `../venv311`.
* All v2 experiments run in this environment.

**Network access from this environment** (`curl`)
* Refused with `curl: (56) CONNECT tunnel failed, response 403`: power.larc.nasa.gov, rest.isric.org, data.gov.in, fao.org, soilhealth.dac.gov.in.
* Reachable: raw.githubusercontent.com, PyPI.

**Tests (locked env):** 77 passed, 1 failed.
* The failure is `test_retrained_yield_model_reproduces_the_saved_one`.
* Point predictions of the retrained model are bit-identical (0 of 443 differ).
* Interval bounds differ by at most 1.3 × 10⁻¹⁵ relative, which is floating-point rounding.
* The test's `np.array_equal` on intervals is stricter than the platform guarantees. To be fixed in Phase 9 with a documented tolerance.

**v1 metrics reproduced from the saved model** (`scratch/v1_check.py`)

| Metric (test 2012–14) | Value |
|---|---|
| Enhanced R² / MAE / MAPE | 92.09% / 0.736 / 16.44% |
| Persistence (last year) R² / MAE / MAPE | 93.48% / 0.574 / 13.72% |
| 3-year mean R² / MAE / MAPE | 93.69% / 0.599 / 14.32% |
| Thresholds τ_accept / τ_flag | 0.7905 / 0.7905 |
| Conformal 80% interval coverage | 77.2% |

The raw quantile interval, before conformal calibration, covers only 63.2% (not reported in v1).

**Archived:** `results_archive/v1_2026-11-28/{reports,models}`, with model SHA-256 values in `MODEL_SHA256.txt`.

**Parallel work started**
* A background research agent checks agronomic thresholds and citations. Output: `agent_out/agronomy/`, outside the project.
* A background research agent checks dataset provenance, public mirrors, post-2014 data and Soil Health Card data. Output: `agent_out/provenance/`, outside the project.
* Neither agent writes into the project; their findings are integrated in Phases 1 and 8.

## Phase 2 — Integration and leakage (2026-12-01)

**Added**
* `pramana/evaluation/temporal.py`: rolling-origin and expanding-window fold definitions.
* `scripts/02b_integration_checks.py`
* `tests/test_leakage_v2.py`: 19 tests.
* `reports/DATA_INTEGRATION_AND_LEAKAGE_REPORT.md`

**Commands:** `../venv311/bin/python scripts/02b_integration_checks.py`, `pytest tests/test_leakage_v2.py` → 19 passed.

**Findings**
* Yield = production / area exactly; 0 duplicate keys; joins neither drop nor multiply records.
* Rabi alignment: Oct Y – Mar Y+1 gives correlation +0.059 against −0.072 for the shifted window. Kharif gives +0.178.
* Telangana is reported separately for every year 1997–2014, so boundaries are consistent.
* Limitations:
  * IMD sub-division averaging is coarse: Maharashtra sub-division departures differ by a median of 30.6 pp.
  * NASA and IMD disagree in the north-eastern hill states.
  * Soil is static; pesticides are national.
* Prediction task declared as an end-of-season estimate. Prediction-time availability violations (national pesticides for year Y; calendar-year annual rainfall for Kharif) are documented.
* No data leakage found. v1 threshold calibration pooled synthetic contradictions; this is fixed in Phase 5.

## Phase 1 — Data provenance (2026-12-01 to 12-02)

**Added:** `reports/DATASET_PROVENANCE_REPORT.md`, `reports/DATASET_AUTHENTICITY_REPORT.md`, `reports/PROVENANCE_MIRROR_CHECKS.csv`, `scripts/00_dataset_manifest.py` (→ `DATASET_MANIFEST.csv`, `DATA_DICTIONARY.csv`), `scripts/verify_refetch.py`; "v2 verification status" section appended to `data/raw/SOURCES.md` (original text untouched).

**Findings**
* Kaggle, DES APY, IMD sub-division rainfall and ECOCROP files are byte-identical (SHA-256) to independent public GitHub copies.
* NASA POWER: not re-fetched (API blocked from the build environment; the attempt is kept in `data/verification/*_cloud-build-environment-blocked`). **UNVERIFIED.** Its rainfall agrees with IMD gauge data.
* SoilGrids: **UNVERIFIED and FLAGGED.** The ISRIC FAQ says the REST API was paused, which conflicts with the recorded download date. Results do not depend on soil (Phase 7 ablation).
* Soil Health Card N/P/K exist only for 2023–25 and were unreachable; not imputed.
* Post-2014 data: India Data Portal APY extract (pinned commit e7223397, SHA recorded) and IMD 2017 → untouched 2015–2017 test (Phase 7.2).

## Phase 3 — Forecasting models (2026-12-01)

**Added:** `pramana/models/forecasters.py`, `ResidualYieldModel` in `pramana/models/yield_model.py`, `scripts/01b_base_paper_investigation.py`, `03b_model_selection_cv.py`, `03c_model_comparison.py`, `03d_cv_significance.py`.

**Findings:** M0–M6 compared on identical records. On tuning years M6 beats M1, M2 and M5 significantly; on the 2012–14 benchmark persistence is best (MALE 0.136) and M6 (0.145) matches the 3-year mean. Weather contributes ~1.8 of the 4.6% gain; soil nothing. Base-paper MAE 0.0182 not reproduced (cause UNVERIFIED); test-row "twins" share crop/year/yield in 100% of rows, identical feature rows in 0%.

## Phase 4–5 — Verifiers and calibration (2026-12-01)

**Added:** `scripts/07_rolling_oof_cases.py`, `09_verifiers_and_calibration.py`, `09b_claim_gate.py`; `pramana/engine/v2.py`; `pramana/evaluation/verifiers.py`, `entry_errors.py`; `models/engine_v2.yaml`, `risk_model_v2.joblib`, `pramana_v2.joblib`.

**Findings:** On rolling-origin OOF cases (2004–2011) the single logistic risk model V7 (AUROC 80.4) beats learned agent fusion V6 (78.1; CI of difference 0.09–5.0) and v1 (72.9). Two-part engine: critical vetoes + V7 risk; τ_flag 0.402 (false rejection ≤ 5%), τ_accept 0.127 (OOF base rate; added because the targets alone collapsed the REVIEW band). v2.0 accepted 11% of injected entry errors on the frozen benchmark; the v2.1 claim gate (Historical WARNING blocks ACCEPT) was selected on OOF entry errors — disclosed as post-hoc — and confirmed on the untouched years.

## Phase 6 — Frozen independent benchmark (2026-12-01)

**Added:** `scripts/08_build_benchmark.py` → `data/benchmark/` (SHA in `FROZEN.json`, committed in 80594f7 *before* any verifier was fitted); `scripts/10_independent_validation.py`; `pramana/evaluation/benchmark_eval.py`.

**Findings (benchmark A, v2.1):** AUROC 79.5, accept/review/flag 70.9/23.5/5.6, false rejection 1.9%, unreliable among accepted 7.0%; v1 AUROC 69.2, false rejection 7.5%. Entry errors accepted: v2.1 1.2%, v1 5.1%. Bug fixed: benchmark rows lost their keys (all verifiers accepted 0%) — merge on keys.

## Phase 7 — Robustness, ablation, untouched test (2026-12-01 to 12-02)

**Added:** `scripts/11_robustness.py`, `12a_extract_external.py`, `12_untouched_2015_2017.py`.

**Findings:** Soil agent, reconciliation, corroboration and Weather agent ablations have no measurable effect. Unseen states with no history (G2) are flagged ~98.6%. Untouched 2015–17 (563 records): M6 MALE 0.166 vs persistence 0.173 (not significant); v2.1 AUROC 83.9 vs v1 69.5 (+14.3, CI 8.3–20.5) vs conformal-only 85.0 (−1.1, CI −4.0–1.9, not distinguishable); interval coverage 70.2%. Bugs fixed: partial IMD annual totals (Karnataka 2012) triggered an impossible-weather veto; OOD score crashed on missing NASA inputs.

## Phase 8 — Agronomic knowledge (2026-12-02)

**Added:** `reports/AGRONOMIC_THRESHOLD_REGISTER.csv` (153 rows), `reports/VERIFIED_REFERENCES.bib` (23 entries), `reports/AGRONOMIC_KNOWLEDGE_REPORT.md`; NOTE header in `configs/crop_requirements.yaml` (values unchanged). Established-cultivation rule: ECOCROP temperature veto → WARNING when ≥ 3 prior records. Heat-metric mismatch (monthly maximum vs daily thresholds) documented, not fixed.

## Phase 9–10 — Software, tests, reproducibility (2026-12-02)

**Added/changed:** API and 3D app serve v2.1 (risk gauge, missing evidence, units, provenance, v2 results); `tests/test_engine_v2.py`, `test_robustness_v2.py`, `test_determinism.py` (rtol 1e-9, documented), `tests/e2e/browser_e2e.py` (screenshots in `reports/screenshots/`); `run_all.py` stages 00–13 with `--smoke`; `requirements-lock.txt`; `REPRODUCIBILITY_GUIDE.md`; `scripts/14_test_report.py` → `reports/SOFTWARE_TEST_REPORT.md`.

**Results:** 120 tests pass (Python 3.11.9, locked versions); coverage 68%; browser E2E 4/4, 0 JS errors. Windows not re-run (PC unreachable).

## Phase 11–12 — Documentation and acceptance audit (2026-12-02)

**Added:** README v2.1 introduction with a generated results block (`<!-- V2 -->` markers, filled by `scripts/13_write_reports.py`), `docs/history/FINAL_PROJECT_REPORT.md`, `docs/history/PROJECT_COMPLETION_REPORT.md`. Weighted completion 75.25% → 88.75%. Verdict: **RESEARCH VALIDATED** (not PAPER READY: manuscript unwritten, NASA/SoilGrids unverified, Windows run pending).

## Clean-clone reproduction (2026-12-02)

A fresh clone of bba27b0 (later commits: documentation only) was run with `run_all.py` (22 stages, 43.1 min). All 71 v2 tables, `engine_v2.yaml` and `KEY_NUMBERS.json` were identical to ≤ 5e-14. The v1 stage tables changed from the 2026-11-28 Windows originals: v2 agent fixes and library versions caused this, and the originals are archived in `results_archive/`. The regenerated outputs were adopted; pytest gave 120 passed. Details are in `REPRODUCIBILITY_GUIDE.md`.

# v2.2 (2026-12-02): final optimisation and validation

**Preservation.** Tag `v2.1`; branch `v2.2-dev`; `results_archive/v2.1_2026-12-02/` (reports and models with SHA-256).

## Task 9a: serialization
* Reproduced the reviewer's `StringDtype` TypeError under pandas 2.2.3 (3 of 5 v2.1 models).
* Added `pramana/serialization.py`: portable dtypes, `.env.json` sidecar, refusal on version/checksum mismatch. Re-saved the models; predictions identical.
* Under pandas 2.2 a strict load refuses with a clear message; with the override the decisions are the same.
* Unused `fusion_v2.joblib` archived. Tests: 140 → 160.

## Task 1: data
* NASA POWER, SoilGrids REST/WCS/files, IMD gridded data and data.gov.in all blocked at the proxy (log in `data/verification/20261201T220751Z_v22-attempt/`). PC offline.
* NASA POWER and SoilGrids excluded from the primary configuration.
* IDP raw file contains 2018–2022, so a genuinely untouched final test became possible. Only record counts and units were read before the freeze.

## Panel
* `pramana/data/panel.py`. Reproduces v2.1 features exactly (2,996 and 563 records).
* Rabi 2017 (59 records) kept with rainfall missing.

## Task 2: predictors (script 20)
* All M6 variants ≈ 0.153 MALE; persistence 0.160.
* Only history dynamics are measurable (−0.0059). Rain, agro, crop-rain, NASA and soil: none. Trend: −0.0005.
* **Selected M6-H** (alpha 1000, shrink 1, modal nested choice).

## Task 3: intervals (script 21)
* N5 selected by the pre-written rule: 81.2% coverage, width 0.36, worst crop 73.8%.
* Under-coverage for < 3 records (66%) and never-reported combinations (30%). Handled by a "not calibrated" flag plus abstention, not by changing the rule.

## Tasks 4, 5, 7: verifiers (scripts 22, 23)
* The conditional risk over-states probability (mean 16.6% vs 12.9%); the three-class risk is calibrated.
* **v2.2a failed** the adoption rule (entry errors accepted 1.11% vs 0.19%; AUROC CI).
* **v2.2b passed.**
* **v2.2c** (τ_flag on flag-eligible reliable cases) passed with FR 5.03% and FLAG recall 22.1%. **Adopted; iteration stopped.**

## Task 6: agents (script 24)
* Heat check advisory; weather-free INFO note; provenance; register v2.2 column.
* Sensitivity: decisions insensitive to the Historical constants; claim gate redundant.

## Task 8: freeze and final test
* Script 25 fitted the final system (train ≤ 2015, interval pool 2013–2017, risk on 2004–2017 out-of-fold cases).
* `FREEZE_v22.json` (58 files) written; committed and tagged `v2.2-freeze`.
* Dry run on 2016–2017 only, then the single final run (tag `v2.2-final-test`).
* Results:
  * M6-H MALE 0.108; significantly better than M1, M2 and v2.1.
  * Interval coverage 86.1% (v2.1 73.9%).
  * Claims: entry errors accepted 0.22% (v2.1 1.42%).
  * **Model-prediction acceptance too permissive** (false acceptance 70.7% vs 40.0%; risk under-predicted with rainfall missing for every case). **Reported; not tuned.**

## Task 9b: software
* E2E covers ACCEPT, REVIEW and FLAG; label overlap fixed.
* Runtime: 53 ms median per case; 186 MB peak.
* Coverage 68%.
* Clean-environment reproduction: see `docs/history/v2.2/FINAL_SOFTWARE_TEST_REPORT.md`.

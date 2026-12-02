# Changelog

## v2.2 (2026-12-02)

**Version control**
* Branch `v2.2-dev`.
* Tags: `v2.1` (preserved baseline), `v2.2-freeze` (frozen before the final test), `v2.2-final-test` (results as produced).

Before/after numbers are in `V2_1_VS_V2_2_COMPARISON.md`.

### Fixed
* **Model loading across environments.**
  * v2.1 models failed under pandas 2.x with `TypeError: StringDtype.__init__() takes from 1 to 2 positional arguments but 3 were given`. Models are now saved with portable dtypes.
  * Each model gets a `<model>.env.json` with library versions and its SHA-256. Loading refuses mismatched versions, a changed file or a missing sidecar, with a clear message (`pramana/serialization.py`, `scripts/check_environment.py`). `run_all.py` warns when the installed packages differ from `requirements-lock.txt`.
* **Risk interpretation.** v2.1's risk was conditional on the error not being 15–30%. v2.2 estimates the unconditional P(error > 30%) with a three-class model. The UI wording is now "estimated chance of a >30% error".
* **Interval under-coverage.** Replaced by a normalised split-conformal interval: 86.1% on 2018–22, against 73.9% for v2.1. Cases with fewer than 3 earlier records are labelled "not calibrated".
* **Missing inputs were filled with all-year state averages.** Inputs are now taken only from the record, the observed rainfall for that state, season and year, or earlier official yields; otherwise they are missing. Each input's source is listed in `input_provenance`.
* **Heat thresholds compared with monthly-extreme temperature.** Now advisory only: INFO severity, no effect on the score.
* **Weather-response check misfired for a weather-free predictor.** Replaced by an INFO note.
* **Risk-gauge threshold labels overlapped** when the two thresholds are close (web app).

### Changed
* **Primary configuration:** NASA POWER and SoilGrids excluded (provenance unverifiable).
* **Predictor:** M6-H (3-year mean × ridge on history dynamics). Weather and soil gave no measurable gain.
* **Engine v2.2:**
  * Part A vetoes.
  * Abstention (REVIEW) without local history.
  * An interval-position and claim-risk check for claimed values.
  * Risk FLAG threshold calibrated on cases eligible for a risk FLAG.
* **Development data now cover 1997–2017.** The 2015–2017 India Data Portal records are development data, not a test.
* **Historical agent constants** are class attributes so they can be varied in sensitivity runs. Defaults are unchanged.

### Added
* `pramana/data/panel.py` (panel to any year; `rain_missing`; `mask_unverified`).
* `pramana/engine/v22.py`.
* `HistoryResidualYieldModel`.
* Scripts:
  * `scripts/19_v22_panel.py` … `28_v22_figures.py`
  * `scripts/check_environment.py`
* Tests: `tests/test_serialization.py` (22), `tests/test_v22.py` (18). The API and E2E tests are version-aware, and the E2E test requires ACCEPT, REVIEW and FLAG.
* `FREEZE_v22.json`: SHA-256 of 58 files frozen before the 2018–2022 test.
* `run_all.py` stages 19–26. Stage 25 checks that a refit is behaviourally identical to the frozen model; stage 26 re-runs the final test and compares it with the committed results. Before stage 26, byte-unstable frozen data and model artifacts are restored from tag `v2.2-freeze` after a content check; code and configuration never are.
* Reports:
  * `FINAL_DATASET_VERIFICATION.md`
  * `FINAL_MODEL_BENCHMARKS.md`
  * `FINAL_VERIFICATION_RESULTS.md`
  * `FINAL_INTERVAL_CALIBRATION.md`
  * `FINAL_AGENT_VALIDATION.md`
  * `FINAL_SOFTWARE_TEST_REPORT.md`
  * `V2_1_VS_V2_2_COMPARISON.md`
  * `FINAL_INDEPENDENT_AUDIT.md`
  * `FINAL_PROJECT_COMPLETION_REPORT.md`
  * `reports/AGRONOMIC_THRESHOLD_REGISTER_v22.csv`
  * figures in `reports/figures/v22/`

### Known problems (not fixed: found on the final test)
* **The v2.2 accept rule is too permissive on 2018–2022 model predictions:** 70.7% false acceptance, against 40.0% for v2.1. The risk model under-predicts when rainfall is missing for every case.
* **FLAG recall is lower than v2.1's.**
* **KNOWN-1:** the weather-free note also triggers for the v1 baseline model (one v1 comparison decision differs on regeneration; v2.1 and v2.2 not affected). The fix touches a frozen file, so it is deferred to the next freeze (`FINAL_SOFTWARE_TEST_REPORT.md` §3).

### Moved
* `models/fusion_v2.joblib` (written by an earlier version of script 09, loaded by nothing) moved to `results_archive/v2.1_2026-12-02/models/`.

## v2.1 (2026-12-02)

Two-part engine, frozen benchmark, untouched 2015–2017 test and data provenance. See `FINAL_PROJECT_REPORT.md` and `PROJECT_COMPLETION_REPORT.md`.

## v1 (2026-11-28)

Base-paper reproduction, five agents, ACS engine, 3D web app. Archived in `results_archive/v1_2026-11-28/`.

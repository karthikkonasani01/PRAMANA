# Changelog

## Publication audit (2026-12-08, branch `publication-audit`)
* README rewritten for the final v2.3 system; the previous README is archived as `docs/history/README_v1_to_v2.2.md`.
* Reproducibility guide made version-neutral and free of local paths; restricted data documented.
* The frozen-checksum test now skips the two licence-restricted files when they are absent (and still checks them when present).
* Audit report: `docs/FINAL_GITHUB_PUBLICATION_AUDIT.md`.
* Clarification: the coverage policy's share was committed before evaluation, but v2.3 outcomes on both test periods were already known. The paper therefore reports it as a retrospective analysis (`paper/docs/11_SCIENTIFIC_CORRECTION_REGISTER.md`, item C5).

## Post-validation experiments (2026-12-05, tag `post-validation-experiments-final`)
* **Package A:** optional coverage-based acceptance policy (`pramana/engine/coverage_policy.py`).
  * The share of 0.74 was chosen on 2008–2017 and pre-registered.
  * It was adopted for batch verification: false acceptance fell from 52.0% to 41.3% (2018–22) and from 63.6% to 27.3% (2023–25).
  * The default mode is unchanged v2.3.
* **Package B:** advance-estimate evidence was blocked, because historical state-wise advance estimates are not publicly available.
* 5 new tests (195 total). Report: `docs/final/POST_VALIDATION_EXPERIMENTS_REPORT.md`.

## Final validation cycle (2026-12-05, tag `final-research-validation`)
No change to models, thresholds, decisions or the web app; the deployed system is the v2.3 release.
* **Data (browser acquisition from official sites):**
  * IMD 0.25° rainfall and 1° Tmax, 1997–2024, reduced to state × season (`scripts/39`).
  * NASA POWER and SoilGrids provenance verified.
  * UPAg 2018-19 to 2024-25 state yields, with a compatibility check against the panel (`scripts/42`).
* **Verifier:** bottleneck diagnosis plus a bounded comparison of 8 candidates (`scripts/40`). None qualifies, so v2.3 is retained.
* **Base paper:** MAE hypotheses H7–H11 tested (`scripts/41`).
* **Independent evaluation:** pre-registered (tag `final-validation-prereg`) one-time evaluation on 132 unseen 2023–25 records (`scripts/43`).
* **Tests:** 8 new (190 total).
* **Reports:**
  * `docs/final/FINAL_VALIDATION_REPORT.md`
  * `docs/verification_v2.3/VERIFICATION_PERFORMANCE_BOTTLENECK_REPORT.md`
  * `docs/final/LIMITATION_RESOLUTION_MATRIX.md`
  * `docs/final/V23_VS_FINAL_COMPARISON.md`
  * `docs/final/FINAL_PROJECT_COMPLETION_REPORT.md`
  * Updated: `docs/final/FINAL_DATASET_VERIFICATION.md`, `docs/final/FINAL_SUPPORTED_RESEARCH_CLAIMS.md`, `docs/final/FINAL_LIMITATIONS_AND_FUTURE_WORK.md`.

## v2.3 final research release (2026-12-05, tag `v2.3-release`)
No model, threshold or decision changes.
* **Claim risk wording:** now a plausibility score, never a calibrated probability (`risk_type`).
* **Submitted value equal to the model prediction:** now decided by the claim rule (`candidate_is_claim`).
* **Final documents:**
  * Release audit: 30/30 recomputation checks.
  * `docs/final/PAPER_READY_RESULTS_V23.md` replaces the v2.1 results, which are archived as superseded.
  * `FINAL_*` documents and `FINAL_DATASET_MANIFEST.csv`.
  * Four verified methods references.
* **Pipeline and tests:**
  * `run_all.py` stage 35 re-runs from tag `v2.3-freeze-2` when frozen code has changed; stages 37–38 added.
  * 5 regression tests (182 total).

## v2.3-verification (2026-12-05)

Model-prediction verifier only. Branch `v2.3-verification`; tags `v2.3-freeze`, `v2.3-freeze-2`.
* **Root cause of v2.2's 70.7% false acceptance:** a rainfall-availability coefficient learned from 59 cases lowered every risk when rainfall was missing; the fixed-probability ACCEPT threshold turned that into mass acceptance (`docs/verification_v2.3/VERIFICATION_ROOT_CAUSE_REPORT.md`).
* **New `pramana/engine/v23.py`:** weather-independent logistic risk, Platt-calibrated on out-of-fold 2014–2017 cases; thresholds from a risk-coverage policy (FR ≤ 5%, out-of-fold FA ≤ 40%); a "risk score" label for evidence patterns without calibration data. Claims and Part A vetoes delegate to the frozen v2.2 engine.
* **2018–2022 (previously seen):** false acceptance 70.7% → 52.0%; non-acceptance recall 29.3% → 48.0%; coverage 79.7%; FR 2.5%; AUROC 74.1 → 73.5 (n.s.). Claims identical; predictor bit-identical.
* **Disclosures:** selection-rule amendment (C2 → S1b); first freeze implemented the rejected V6 and was corrected.
* **Integration:** API and pipeline (`_verify_v23`), frontend risk label, 15 new tests (177 total), `run_all.py` stages 30–36. The v2.2 final test is re-run from its tag in a git worktree.

## v2.2 (2026-12-02)

**Version control**
* Branch `v2.2-dev`.
* Tags: `v2.1` (preserved baseline), `v2.2-freeze` (frozen before the final test), `v2.2-final-test` (results as produced).

Before/after numbers are in `docs/history/v2.2/V2_1_VS_V2_2_COMPARISON.md`.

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
  * `docs/final/FINAL_DATASET_VERIFICATION.md`
  * `docs/history/v2.2/FINAL_MODEL_BENCHMARKS.md`
  * `docs/history/v2.2/FINAL_VERIFICATION_RESULTS.md`
  * `docs/history/v2.2/FINAL_INTERVAL_CALIBRATION.md`
  * `docs/history/v2.2/FINAL_AGENT_VALIDATION.md`
  * `docs/history/v2.2/FINAL_SOFTWARE_TEST_REPORT.md`
  * `docs/history/v2.2/V2_1_VS_V2_2_COMPARISON.md`
  * `docs/history/v2.2/FINAL_INDEPENDENT_AUDIT.md`
  * `docs/final/FINAL_PROJECT_COMPLETION_REPORT.md`
  * `reports/AGRONOMIC_THRESHOLD_REGISTER_v22.csv`
  * figures in `reports/figures/v22/`

### Known problems (not fixed: found on the final test)
* **The v2.2 accept rule is too permissive on 2018–2022 model predictions:** 70.7% false acceptance, against 40.0% for v2.1. The risk model under-predicts when rainfall is missing for every case.
* **FLAG recall is lower than v2.1's.**
* **KNOWN-1:** the weather-free note also triggers for the v1 baseline model (one v1 comparison decision differs on regeneration; v2.1 and v2.2 not affected). The fix touches a frozen file, so it is deferred to the next freeze (`docs/history/v2.2/FINAL_SOFTWARE_TEST_REPORT.md` §3).

### Moved
* `models/fusion_v2.joblib` (written by an earlier version of script 09, loaded by nothing) moved to `results_archive/v2.1_2026-12-02/models/`.

## v2.1 (2026-12-02)

Two-part engine, frozen benchmark, untouched 2015–2017 test and data provenance. See `docs/history/FINAL_PROJECT_REPORT.md` and `docs/history/PROJECT_COMPLETION_REPORT.md`.

## v1 (2026-11-28)

Base-paper reproduction, five agents, ACS engine, 3D web app. Archived in `results_archive/v1_2026-11-28/`.

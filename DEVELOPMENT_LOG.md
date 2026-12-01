# PRAMANA v2 — Development log

Each entry records what was done, the files changed, the commands run and the actual results.

## Phase 0 — Preservation and baseline (2026-12-01)

**Project state**
* The team's PC was not reachable (`device not connected to the bridge`), so it could not be checked for changes made after 2026-11-28.
* Work starts from the 2026-11-28 snapshot (after the 3D web-app merge) plus `PROJECT_AUDIT_REPORT.md`.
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

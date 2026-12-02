# Final software test report (v2.2, Task 9)

**Environment:** Python 3.11.9 with the pins in `requirements-lock.txt` (numpy 2.4.6, pandas 3.1.1, scikit-learn 1.9.1, joblib 1.6.0, fastapi 0.165.0), Linux x86-64.

**Logs:** `reports/tables/v22_final/`, `reports/screenshots/e2e_result.json`, `reports/v22/`.

## 1. Model serialization and dependency validation

| Test | Result |
|---|---|
| Reproduce the external reviewer's error | Reproduced: pandas 2.2.3 + v2.1 models gave `TypeError: StringDtype.__init__() takes from 1 to 2 positional arguments but 3 were given` (3 of 5 models) |
| Cause | pandas 3 pickles string columns as `StringDtype(storage, na_value)`; pandas 2 accepts one argument |
| Fix | `pramana/serialization.py`: portable object dtypes, a `.env.json` sidecar with versions and SHA-256, refusal on mismatch |
| Re-saved models, locked environment | M6 predictions identical (max diff 0.0); 8 API presets identical apart from timing fields |
| Strict load in pandas 2.2.3 | **Refused** with "pandas: model written with 3.1.1, this environment has 2.2.3" |
| Override load in pandas 2.2.3 | Same 8 decisions; M6 predictions differ by ≤ 2.8e-14 |
| `scripts/check_environment.py` | Exit 0 in the locked environment (all packages match; 8 models load) |

## 2. Automated test suite: 160 passed, 0 failed

| File | Tests | Covers |
|---|---:|---|
| `test_data_and_leakage.py` | 11 | Data preprocessing, yield recomputation, joins |
| `test_leakage_v2.py` | 19 | Temporal folds, no future data in features |
| `test_v22.py` | 18 | v2.2 panel integrity (history uses earlier years only; dev panel ≤ 2017); exclusion of unverified inputs; **verification boundary tests** (τ_accept / τ_flag edges, claim z = 1 / z_flag edges, vetoes); **missing-data tests** (no average filling, provenance, abstention); calibration of the frozen risk; heat advisory; weather-free stress note |
| `test_serialization.py` | 22 | Sidecars and checksums for every model; no pickled `StringDtype`; tamper, mismatch and override behaviour |
| `test_api.py` | 18 | API integration: presets, evidence trail, provenance, runs, path safety |
| `test_engine.py`, `test_engine_v2.py`, `test_calibration.py` | 30 | v1 and v2.1 engines, thresholds |
| `test_agents.py`, `test_district.py`, `test_helpers.py`, `test_fetch_definitions.py` | 33 | Agents, district review, helpers, fetch definitions |
| `test_determinism.py`, `test_robustness_v2.py` | 9 | Determinism (rtol 1e-9), robustness |

* **Run time:** 532 s with coverage.
* **Line coverage of `pramana/`: 68%.**
  * Highest: agents 83–99%, API 96%, pipeline 86%, the v2.2 engine 82%.
  * Lowest: build and analysis modules exercised by the pipeline scripts rather than unit tests (`panel.py` 22%, `summary.py` 0%, `scenarios.py` 13%).

## 3. Clean-environment reproduction

**Setup**
* Fresh `git clone` of commit 98bdfc7 into an empty folder.
* Fresh virtual environment created with uv from **`requirements-lock.txt` only**.
* The pinned 56 MB IDP raw file copied in (SHA-checked).

**Commands, in order:** `scripts/check_environment.py`, `pytest`, `run_all.py` (all stages 00–26).

| Check | Result |
|---|---|
| `check_environment.py` | Packages match the lock; all models load |
| `pytest` | **160 passed**, 0 failed (34 s) |
| v2.1 stages 00–13: 70 result tables compared with the working copy | All v2.1 (`p*`) tables **identical**. v1 stage tables: two new evidence columns (`y_model`, `interval_calibrated`), and **one** changed v1-baseline decision (known issue KNOWN-1 below) |
| v2.2 panel and development outputs (stages 19–24, 37 files incl. per-case tables) | **Identical** (max difference 0.0). The newer code adds a `y_model` column, equal to the `sqrt(y_lo·y_hi)` used in the analysis to 2e-16. |
| Stage 25: refit of the frozen v2.2 system | **Identical behaviour** on 1,065 records (predictions, intervals, risks, decisions: difference 0); `engine_v22.yaml` byte-identical |
| Stage 26: final 2018–2022 test re-run | First attempt: **correctly refused** by the freeze check, because the pipeline had regenerated two frozen artifacts with different bytes (gzip timestamp; pickle hash seed). `run_all.py` now restores only such data/model artifacts from tag `v2.2-freeze`, after checking that the content is equal. Re-run: **every table and all 7 per-case files identical** to the committed results (difference 0.0). |
| Wall time | ≈ 71 min for stages 00–26 (one shared CPU) + 6 min for the stage-26 re-run |

**KNOWN-1 (found by this reproduction)**
* **What changed:** v2.2's weather-free note in the Weather agent is triggered by "normal-weather prediction = prediction". This is also true of the **v1 baseline** model, which ignores the weather columns that are changed.
* **Effect:** in v1's stage-04 comparison, 45 stressful-season cases of the baseline model get the v2.2 note instead of the v1 check, and one more case is accepted (95 vs 94 of 443).
* **Not affected:** v2.1 and v2.2 results.
* **Why it is not fixed:** the fix is in `pramana/agents/weather_agent.py`, a frozen file. Changing it would make the final test un-reproducible under the freeze check. The committed v1 tables keep the correct v1 behaviour (they were generated before v2.2), and this note documents the difference. Fix it in the next version, together with a new freeze.

## 4. Browser end-to-end test (Playwright, Chromium)

| Case | API decision | Page badge | Risk gauge | Pass |
|---|---|---|---|---|
| Arunachal Pradesh rice 2013 | ACCEPT | ACCEPT | Shown | ✓ |
| Karnataka sweet potato 2013 | FLAG | FLAG | Shown | ✓ |
| Jammu & Kashmir potato, Kharif 2014 | REVIEW (abstain: no local history) | REVIEW | Shown | ✓ |
| Punjab wheat 2013, claim 45 t/ha | FLAG (Part A veto) | FLAG | Shown | ✓ |

* **All three decisions covered;** 0 JavaScript errors; the results page and classic dashboard load. Screenshots are in `reports/screenshots/`.
* **Defect found and fixed:** the ACCEPT and FLAG threshold labels overlapped on the risk gauge when the thresholds were close (frontend CSS only).

## 5. Runtime and memory (`scripts/27_runtime_benchmark.py`, 1 CPU)

| Measure | Value |
|---|---|
| Model load | 1.19 s (7.1 MB file) |
| Single-case verification, 60 cases | Median 52.9 ms, p95 76.0 ms, max 137.6 ms |
| Batch (209 records, all agents + engine) | 2.83 s (74 records/s) |
| Peak resident memory | 186 MB |

## 6. Not tested

| Item | Status | Reason |
|---|---|---|
| Windows PC | **BLOCKED** | The PC was offline at every check |
| macOS | Not tested | No machine available |

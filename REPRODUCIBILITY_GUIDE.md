# Reproducibility guide

Everything in `reports/`, `models/` and `reports/PAPER_READY_RESULTS_v21_superseded.md` are produced by code from the files in `data/`. No number in the generated reports is typed by hand.

> The final v2.3 results and how to reproduce the paper's tables are summarised in the README section *Reproducing the paper's results*. The base-paper Kaggle data and the ECOCROP table are not distributed with the repository; download them as described in `data/raw/SOURCES.md` before running `run_all.py`.

## 1. Environment

The results were produced with **Python 3.11.9** and the exact versions in `requirements-lock.txt` (numpy 2.4.6, pandas 3.1.1, scikit-learn 1.9.1). Use them.

**Windows**

```bat
cd PRAMANA
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements-lock.txt
:: behind an HTTPS-inspecting network:  pip install --use-feature=truststore -r requirements-lock.txt
pip install pytest-cov playwright      :: optional: coverage report and browser test
```

**Linux / macOS (any Python 3.11 works; uv shown)**

```bash
uv python install 3.11.9 && uv venv -p 3.11.9 .venv && source .venv/bin/activate
uv pip install -r requirements-lock.txt pytest-cov
```

Other versions of numpy, scikit-learn or the OS change results only at the level of floating-point rounding. The tests allow a 1e-9 relative tolerance for that (`tests/test_determinism.py`).

## 2. Commands

| Purpose | Command | Time (laptop) |
|---|---|---|
| Smoke test: checksums, dataset build, benchmark hash, core tests | `python run_all.py --smoke` | ~2 min |
| **Full research reproduction** (all stages 00–13) | `python run_all.py` | see `reports/tables/run_all_timing.csv` |
| Restart from a stage | `python run_all.py --from 07` | — |
| Selected stages | `python run_all.py --only 10 11 13` | — |
| Tests | `pytest -q` | < 1 min |
| Test report with coverage | `python scripts/14_test_report.py` | ~1–3 min |
| Web app | `uvicorn pramana.api.app:app` → http://127.0.0.1:8000 (3D app), `/classic` (old dashboard) | — |
| Browser end-to-end test | `uvicorn pramana.api.app:app --port 8765` then `python tests/e2e/browser_e2e.py` (`playwright install chromium` first, or `--chrome <path to chrome.exe>`) | ~3 min |
| Verify raw data | `python scripts/00_dataset_manifest.py --check` | seconds |
| Independent re-fetch of NASA POWER and SoilGrids (needs internet; writes only to `data/verification/`) | `python scripts/verify_refetch.py` | NASA ~5 min; SoilGrids ~12 min (fair-use pacing) |

**Network.** `run_all.py` never downloads anything. The only scripts that use the network are `verify_refetch.py`, `fetch_nasa_power.py`, `fetch_soilgrids.py` and `12a_extract_external.py --download`.

## 3. Stages

The stage list is in `run_all.py`.

| Stage | Script | Produces |
|---|---|---|
| 00 | `00_dataset_manifest.py --check` | Raw-file SHA-256 check against `reports/DATASET_MANIFEST.csv` |
| 01, 01b | base-paper reproduction and MAE / twin investigation | `stage1_*`, `p3_base_paper_*` |
| 02, 02b, 02m | integrated dataset, integration checks, manifest and data dictionary | `data/processed/`, `p2_*` |
| 03 | v1 models | `models/pramana_baseline.joblib`, `pramana_enhanced.joblib`, `stage3_*` |
| 03b–03d | rolling-origin model selection, M0–M6 comparison, significance | `p3_*`, `models/pramana_m6_residual.joblib` |
| 04–06 | v1 engine evaluation (kept for comparison), offline demo, district review | `stage6_*`, `stage7_*`, `models/pramana.joblib` |
| 07 | rolling-origin OOF verification cases 2004–2011 | `p4_oof_*` |
| 08 | **frozen benchmark: hash check only, never rebuilt** | — |
| 09, 09b | verifier comparison, v2 engine calibration, claim gate | `p4_*`, `p5_*`, `models/engine_v2.yaml`, `risk_model_v2.joblib`, `verifier_bundle_v2.joblib`, **`pramana_v2.joblib`** |
| 10 | frozen-benchmark evaluation | `p6_*` |
| 11 | robustness, ablation, sensitivity | `p7_*` |
| 12a, 12 | external extract; untouched test 2015–2017 | `p7_untouched_*` |
| 13 | generated reports and run manifest | `reports/*_REPORT.md`, `reports/PAPER_READY_RESULTS_v21_superseded.md`, `reports/KEY_NUMBERS.json`, `reports/run_manifest.json` |

## 4. What is recorded

| Item | Where |
|---|---|
| Python, package versions, platform, git commit, seeds, split definitions, SHA-256 of models / configs / datasets / benchmark | `reports/run_manifest.json` |
| Run time per stage | `reports/tables/run_all_timing.csv` |
| Raw-data checksums | `reports/DATASET_MANIFEST.csv` |
| Frozen benchmark hash and creation time | `data/benchmark/FROZEN.json` |
| External data source commits and checksums | `data/external/EXTRACT_INFO.json` |
| Development history with commands and results | `docs/history/DEVELOPMENT_LOG.md` and the git history |

## 5. Versions of results

| Version | Where | Notes |
|---|---|---|
| v1 (2026-11-28) | `results_archive/v1_2026-11-28/` and git tag `v1-2026-11-28` | Results and models exactly as before this work |
| v2.1 (current) | `reports/`, `models/` | The v1 stages (01–06) still run and produce v1-comparable tables. `models/pramana.joblib` is the v1 system; `models/pramana_v2.joblib` is the deployed system. |

## 6. Known reproducibility limits

* The benchmark years 2012–2014 were seen during v1 development.
* NASA POWER and SoilGrids cannot be re-downloaded from the build environment, so their values are reproduced from the shipped files, not from the APIs (`reports/DATASET_AUTHENTICITY_REPORT.md`).
* The untouched-test extract is committed. Its 56 MB raw source is not; `scripts/12a_extract_external.py --download` fetches it from a pinned GitHub commit and checks its SHA-256.

## Clean-clone verification (2026-12-02)

`git clone` of commit bba27b0 (later commits change only documentation, YAML comments and the README/test-report writers) into an empty folder, then `python run_all.py` (Python 3.11.9, `requirements-lock.txt`, Linux): **22 stages finished in 43.1 min**.

| Output | Result |
|---|---|
| All v2 tables (`p2_*`–`p7_*`, 71 tables compared), `models/engine_v2.yaml`, `reports/KEY_NUMBERS.json` | **Identical** (largest relative difference 4.5e-14; only wall-clock `fit_seconds` / timing columns differ) |
| v1 headline (enhanced model, test R² 92.09%) | Identical |
| v1 stage tables (`stage1_*`, `stage3_*`, `stage6_*`, `stage7_*`) | **Differ from the 2026-11-28 files**: those were made on Windows with the old library versions and pre-v2 agent code. v2 fixes (established-cultivation rule, partial-annual rainfall flag) change some v1-engine decisions, and the weather+soil comparison model differs by ≤ 0.02 t/ha across library versions. |

The working copy now holds the regenerated outputs. The 2026-11-28 originals are kept unchanged in `results_archive/v1_2026-11-28/`. After adopting the regenerated files, `pytest` gave 120 passed.

## v2.2 (2026-12-02)

### Environment check
```bash
pip install -r requirements-lock.txt          # Python 3.11 (3.11.9 used)
python scripts/check_environment.py           # packages vs lock + every model loads safely; exit code 0 = OK
```
* **Models are version-checked.** Each `models/*.joblib` has a `.env.json` with library versions and SHA-256.
* **Loading refuses** a different Python major.minor, numpy major, pandas major, scikit-learn major.minor or joblib major, with a message naming the difference.
* **Override:** `PRAMANA_ALLOW_ENV_MISMATCH=1` downgrades only the version check to a warning, never the checksum check.

### v2.2 stages (`python run_all.py --from 19`)

| Stage | Script | Output | Time (Linux, 1 CPU) |
|---|---|---|---|
| 19 | `19_v22_panel.py` | `data/processed/panel_v22_dev_1997_2017.csv.gz` | ~1.5 min |
| 20 | `20_v22_predictors.py` | `reports/tables/v22/predictor_*` | ~15 min |
| 21 | `21_v22_intervals.py` | `reports/tables/v22/interval_*`, `m6h_oof.csv.gz` | ~1 min |
| 22 | `22_v22_oof_tables.py` | `reports/tables/v22/oof_*.csv.gz` | ~10 min |
| 23 | `23_v22_verifiers.py` | `reports/tables/v22/risk_*`, `verifier_*`, `engine_*`, `eval_*` | ~3 min |
| 24 | `24_v22_sensitivity.py` | `reports/tables/v22/sensitivity_rules.csv` | ~15 min |
| 25 | built-in check | Refits the frozen system and compares it **by behaviour** with `models/pramana_v22.joblib` | ~1 min |
| 26 | built-in check | Re-runs `26_v22_final_test.py` (which first verifies all 58 SHA-256 in `FREEZE_v22.json`) and compares with the committed `reports/tables/v22_final/` | ~3 min |

**About stage 25.** Pickle bytes are not reproducible across processes: Python randomises string hashing, which changes the order of pickled sets. Stage 25 therefore compares predictions, intervals, risks and decisions on 1,065 records. In the working copy all differences were 0, and `engine_v22.yaml` was byte-identical.

**Stages 26–28**
* **Stage 26** needs `data/external/raw/crop-wise-area-production-yield.csv` (56 MB, gitignored). Fetch it with `python scripts/12a_extract_external.py --download`; its SHA-256 is checked.
* **Figures and benchmark:** `python scripts/28_v22_figures.py` and `python scripts/27_runtime_benchmark.py`.

### Freeze protocol
* `FREEZE_v22.json` was written at 23:00:43 UTC on 2026-12-01 and committed under tag `v2.2-freeze` before 2018–2022 data were extracted.
* The final test was run once. Its output is committed unchanged under tag `v2.2-final-test`.
* Changing any frozen file makes `26_v22_final_test.py` refuse to run.

### Clean-environment reproduction of v2.2 (2026-12-02)

**Setup:** fresh clone of 98bdfc7 and a fresh uv environment from `requirements-lock.txt`.

**Results**
* `check_environment.py`: OK.
* `pytest`: 160 passed.
* `run_all.py` stages 00–26 took ≈ 71 min.
* **Identical:** all v2.1 tables; all v2.2 development outputs; the stage-25 refit (behaviour); the stage-26 final test (every table and per-case file, difference 0.0).
* **Restore step needed:** the first stage-26 attempt was refused by the freeze check because of byte-unstable regenerated artifacts. Hence the restore step described above.
* **Known difference:** KNOWN-1 (one v1-baseline decision; `docs/history/v2.2/FINAL_SOFTWARE_TEST_REPORT.md` §3).

### Getting the full history (tags `v2.1`, `v2.2-freeze`, `v2.2-final-test`)
The project zip has no `.git` folder. The history is delivered separately as `PRAMANA_PROJECT_history.bundle`:
```bash
git clone -b v2.2-dev PRAMANA_PROJECT_history.bundle PRAMANA_PROJECT
cd PRAMANA_PROJECT
git tag                                                          # v1-2026-11-28, v2.1, v2.2-freeze, v2.2-final-test
python scripts/12a_extract_external.py --download                # 56 MB IDP raw file (SHA-checked), needed by stage 26
```
`python scripts/29_v22_audit.py` checks the freeze, the timeline and every headline number. It needs the git history.

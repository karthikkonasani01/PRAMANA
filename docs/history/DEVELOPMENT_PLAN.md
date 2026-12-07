# PRAMANA v2 — Development plan

Started 2026-12-01. Input: `docs/history/PROJECT_AUDIT_REPORT.md` (audit of the 2026-11-28 snapshot).
Progress, commands and actual results are recorded in `docs/history/DEVELOPMENT_LOG.md`.

## Ground rules

* v1 results are frozen in `results_archive/v1_2026-11-28/` and git tag `v1-2026-11-28`.
* Raw files in `data/raw/` are never modified. Re-downloads go to `data/verification/`.
* Primary execution environment: Python 3.11.9 with `requirements-lock.txt` — the versions that produced v1.
* **Years 2012–2014 are a previously-seen benchmark.** They were used in v1 and influenced v1 design decisions. No v2 choice (features, hyperparameters, weights, thresholds) may be tuned on them.
  * All v2 tuning uses **rolling-origin out-of-fold (OOF) results for years ≤ 2011**.
  * No genuinely untouched later test period exists unless Phase 1 finds compatible post-2014 data. If none is found, this is disclosed.
* **The independent benchmark (Phase 6) is defined and frozen** (file + SHA-256 + git commit) **before** any v2 verifier is tuned. Its cases are not built from the engine's own thresholds.
* Negative results are reported as they are.

## Execution order and acceptance criteria

| # | Phase | Main outputs | Acceptance criteria |
|---|---|---|---|
| 0 | Preservation and baseline | `results_archive/v1_2026-11-28/`; `docs/history/DEVELOPMENT_LOG.md`; locked env recreated | v1 metrics reproduced in the locked env (R² 92.09%, persistence 93.48%, 3-yr mean 93.69%); test status recorded |
| 1 | Dataset provenance | `data/raw/SOURCES.md`, `reports/DATASET_PROVENANCE_REPORT.md`, `DATASET_AUTHENTICITY_REPORT.md`, `DATA_DICTIONARY.csv`, `DATASET_MANIFEST.csv`, `scripts/verify_refetch.py` | Every raw file has: origin, classification (reported / gauge / reanalysis / modelled / derived), units, checksum, rows × cols, coverage, licence or "UNVERIFIED", acquisition evidence or "UNVERIFIED". Blocked sources have the exact error recorded. |
| 2 | Integration and leakage | `reports/DATA_INTEGRATION_AND_LEAKAGE_REPORT.md`, new leakage tests, rolling-origin fold definitions | Prediction task declared, and each input's availability at prediction time checked. Rabi year alignment checked. Leakage tests cover temporal, geographic, target, preprocessing, history, calibration. |
| 3 | Prediction models | `reports/MODEL_COMPARISON_REPORT.md`, `BASE_PAPER_REPRODUCTION_FINAL.md`, `MODEL_SELECTION_REPORT.md`, tables and plots | M0–M6 on identical records and splits. Rolling-origin CV for tuning (years ≤ 2011). Clustered bootstrap CIs. Per-crop and per-state metrics. MAE discrepancy investigated. Selected predictor justified, including if persistence wins. |
| 6a | Independent benchmark (frozen) | `data/benchmark/`, definitions doc, SHA-256 | Categories A–J built without engine thresholds; synthetic, real, suspected and corroborated cases kept separate |
| 4 | Verifiers | V1–V6 (+ monolithic single-verifier baseline) | Fitted only on OOF years ≤ 2011; compared on identical predictions and labels; reasons for v1's weak real-error ranking diagnosed |
| 5 | Three-way calibration | `reports/VERIFICATION_CALIBRATION_REPORT.md`, `models/engine_v2.yaml` | Thresholds from real OOF cases only. REVIEW band non-empty. Targets (≤ 5% false rejection, ≤ 10% unreliable among accepted) met or the trade-off reported. Conformal coverage by subgroup. |
| 6b | Independent validation | `reports/INDEPENDENT_VALIDATION_REPORT.md` | Metrics per category with denominators; no pooled real + synthetic headline; methods compared at matched false-flag rate and matched acceptance |
| 7 | Robustness | `reports/ROBUSTNESS_AND_ABLATION_REPORT.md` | Leave-one-state-out (with and without local history), rolling-origin, missing-data, noise, updated ablation and sensitivity |
| 8 | Agronomic knowledge | `reports/AGRONOMIC_KNOWLEDGE_REPORT.md`, `AGRONOMIC_THRESHOLD_REGISTER.csv`, `VERIFIED_REFERENCES.bib` | Every threshold classified; cited sources checked against their numbers; no invented citations |
| 9 | Software | `reports/SOFTWARE_TEST_REPORT.md`, screenshots | Full suite passes in the locked env. Determinism test uses a documented tolerance. Coverage measured. Browser end-to-end tests show ACCEPT / REVIEW / FLAG through the real UI. |
| 10 | Reproducibility | `run_all.py` stages 0–12, `REPRODUCIBILITY_GUIDE.md`, `reports/run_manifest.json` | One command rebuilds everything; a quick smoke command exists; checksums, versions, seeds and splits recorded |
| 11 | Documentation | README, `docs/history/FINAL_PROJECT_REPORT.md`, `PAPER_READY_RESULTS.md` | Every number traceable to a generated table; published vs reproduced vs ours vs future work kept separate |
| 12 | Acceptance audit | `docs/history/PROJECT_COMPLETION_REPORT.md` | Milestones rescored with evidence; verdict given |

## Known blockers at start

* The team's PC (Windows) is not reachable from this session, so changes made after 2026-11-28 cannot be checked. Windows-specific verification must be run by the team (commands in `REPRODUCIBILITY_GUIDE.md`).
* From this environment, NASA POWER, ISRIC SoilGrids, data.gov.in and fao.org all refuse connections (`CONNECT tunnel failed, response 403`). Independent re-fetching therefore has to be run on the team's PC with `scripts/verify_refetch.py`.

# Project completion report — final acceptance audit (Phase 12)

* **Compared with:** `docs/history/PROJECT_AUDIT_REPORT.md` (2026-12-01, snapshot of 2026-11-28).
* **Evidence:** generated reports in `reports/`, `docs/history/DEVELOPMENT_LOG.md` and the git history (tag `v1-2026-11-28` → HEAD).
* **Rule:** a fraction is never raised just because a file exists. Every number quoted is from a generated table.

## 1. Milestones

| Milestone (weight) | Before | Now | Work performed | Main files | Evidence | Remaining limitation |
|---|---:|---:|---|---|---|---|
| Base paper study & gap (5%) | 0.90 | 0.95 | MAE discrepancy investigated (5 hypotheses, 30 seeds, six-crop variant); twin leakage characterised precisely | `scripts/01b_*`, `reports/BASE_PAPER_REPRODUCTION_FINAL.md` | Group twins in 100% of test rows; exact duplicate rows 0% | Published MAE unexplained; no written literature review |
| Dataset collection & verification (15%) | 0.75 | 0.85 | Public copies matched by SHA-256; licences checked; post-2014 data found and integrated; Soil Health Card availability checked; re-fetch script with evidence logging | `reports/DATASET_*`, `PROVENANCE_MIRROR_CHECKS.csv`, `scripts/verify_refetch.py`, `data/external/` | 4 sources byte-identical to independent copies; overlap check 99.2% | NASA POWER unverified; SoilGrids unverified with a documented conflict; Kaggle and data.gov.in licences unconfirmed |
| Preprocessing & integration (10%) | 0.90 | 0.95 | Prediction task declared; input availability table; Rabi alignment tested; Telangana checked; IMD aggregation sensitivity; partial-annual bug fixed; 19 leakage tests | `scripts/02b_*`, `tests/test_leakage_v2.py`, `reports/DATA_INTEGRATION_AND_LEAKAGE_REPORT.md` | 0 duplicate keys; yield recompute error 0.0 | Simple (not area-weighted) IMD state means; 1–3 points per state for NASA and soil |
| Base paper reproduction (10%) | 0.85 | 0.90 | As above | as above | R² reproduced (99.99% tuned test) | MAE 3.4× the published value |
| Enhanced ML model (10%) | 0.65 | 0.90 | M0–M6 on identical records; rolling-origin selection; clustered bootstrap; per-crop and per-state results; feature-group ablation; untouched test | `scripts/03b–03d`, `pramana/models/forecasters.py`, `reports/MODEL_COMPARISON_REPORT.md`, `MODEL_SELECTION_REPORT.md` | M6 MALE 0.166 vs persistence 0.173 on 2015–17 | Gain over persistence is small and not significant |
| Agronomic agents (15%) | 0.85 | 0.85 | All five kept and tested; established-cultivation veto rule; thresholds registered and checked against sources | `reports/AGRONOMIC_*`, `VERIFIED_REFERENCES.bib` | 52 thresholds verified, 13 partly, 5 not supported | Heat metric mismatch unfixed; Crop, Weather and Soil scores carry no real-error signal; Historical constants not individually sensitivity-tested |
| Verification engine (10%) | 0.80 | 0.90 | Two-part engine; calibration on real OOF cases; real REVIEW band; claim gate; bootstrap of thresholds | `pramana/engine/v2.py`, `scripts/09*`, `reports/VERIFICATION_CALIBRATION_REPORT.md` | τ_accept 0.127 < τ_flag 0.402; untouched false rejection 4.1% | Claim gate post-hoc (validated on OOF and untouched data); interval under-covers |
| Comparative evaluation & robustness (15%) | 0.55 | 0.90 | Frozen independent benchmark (A–J); V0–V9 at matched rules; LOSO; missing data; noise; ablation; sensitivity; untouched test with CIs | `scripts/08, 10–12`, `reports/INDEPENDENT_VALIDATION_REPORT.md`, `ROBUSTNESS_AND_ABLATION_REPORT.md` | v2.1 vs v1 +14.3 AUROC (CI 8.3–20.5) on untouched data | No human or expert review; benchmark years previously seen; Windows run pending |
| Dashboard & website (5%) | 0.90 | 0.95 | API and 3D app serve v2.1 (risk gauge, missing evidence, units, provenance, v2 results); browser E2E of all decisions; screenshots | `pramana/api/app.py`, `frontend/`, `tests/e2e/`, `reports/screenshots/` | 4 of 4 browser cases pass, 0 JS errors | Not yet re-run on Windows |
| Research paper & documentation (5%) | 0.40 | 0.75 | Generated reports; `PAPER_READY_RESULTS.md`; reproducibility guide; final report | root and `reports/*.md` | Every report number generated from tables | Manuscript not written |

## 2. Weighted completion

| Milestone | Weight | Before | Now | Weighted now |
|---|---:|---:|---:|---:|
| Base paper study | 5 | 0.90 | 0.95 | 4.75 |
| Dataset collection & verification | 15 | 0.75 | 0.85 | 12.75 |
| Preprocessing & integration | 10 | 0.90 | 0.95 | 9.50 |
| Base paper reproduction | 10 | 0.85 | 0.90 | 9.00 |
| Enhanced ML model | 10 | 0.65 | 0.90 | 9.00 |
| Agronomic agents | 15 | 0.85 | 0.85 | 12.75 |
| Verification engine | 10 | 0.80 | 0.90 | 9.00 |
| Comparative evaluation & robustness | 15 | 0.55 | 0.90 | 13.50 |
| Dashboard & website | 5 | 0.90 | 0.95 | 4.75 |
| Research paper & documentation | 5 | 0.40 | 0.75 | 3.75 |
| **Total** | 100 | **75.25%** | | **88.75%** |

**Separate assessments**

| Assessment | Before | Now |
|---|---|---|
| Software implementation | ≈ 90% | **≈ 95%** |
| Scientific experimental validation | ≈ 60% | **≈ 85%** |
| Research paper readiness | ≈ 35% | **≈ 65%** |

## 3. Acceptance conditions

| Condition | Status |
|---|---|
| Authentic, traceable datasets; unresolved provenance disclosed | Met. Two sources disclosed as unverified, and results shown not to depend on them. |
| Leakage-free evaluation methodology | Met (tests + rolling origin + frozen benchmark + untouched years) |
| Genuine trained models and outputs | Met |
| Naive forecasting baselines | Met (M0–M2) |
| Fair model and verifier comparisons | Met (identical records, matched rules, bootstrap CIs) |
| Five functional agent components | Met |
| Scientifically documented rules | Met (register and references); heat-metric mismatch documented |
| Meaningful ACCEPT / REVIEW / FLAG | Met (REVIEW 25.2% on untouched data) |
| Independent evaluation beyond self-generated rule violations | Met (untouched years, external typology, FAOSTAT bound). No expert review. |
| Missing-data and geographic evaluation | Met |
| Reproducible results | Met on Linux with the locked versions. **Clean-clone `run_all.py` (43 min): all v2 tables identical to ≤ 5e-14** (`REPRODUCIBILITY_GUIDE.md`). Windows pending. |
| Working end-to-end application | Met (browser E2E) |
| Mandatory tests pass | Met: 120 / 120 on Linux; Windows pending |
| Verified references, honest limitations | Met |
| Research-ready results and documentation | Met for results; manuscript to be written |

**Project completion is not the same as confirming the hypothesis.**
* The verification layer is validated.
* The hypothesis that the multi-agent combination ranks real errors better than simple checks is **not** confirmed.
* The ML predictor's advantage over persistence is small.

## 4. Verdict

**RESEARCH VALIDATED.** The core implementation and the scientific evaluation are complete, including negative results.

To reach **PAPER READY**:
1. Write the manuscript from `PAPER_READY_RESULTS.md`.
2. Run `scripts/verify_refetch.py` on an internet-connected machine and add the evidence.
3. Re-run `pytest`, `run_all.py --smoke` and the browser test on Windows.

## 5. Top remaining tasks

1. Write the IEEE-style manuscript (contributions, negative results and unsupported claims are listed in `PAPER_READY_RESULTS.md`).
2. Re-fetch NASA POWER and SoilGrids (`scripts/verify_refetch.py`). If the SoilGrids REST API is still paused, rebuild the soil file from ISRIC WCS.
3. Run the full test suite, smoke run and browser test on the team's Windows PC; commit the outputs.
4. Replace the monthly-maximum heat metric with daily degree-days (IMD gridded or POWER daily), then use the literature thresholds.
5. Sensitivity of the Historical agent's envelope (2.5× / 0.25×), z-warning (3.5) and σ floors, which drive Part A and the claim gate.
6. Decide whether unseen states without history should give REVIEW rather than FLAG (currently mostly FLAG).
7. Improve interval coverage, for example per-crop conformal calibration evaluated on rolling-origin data.
8. Area-weighted IMD state rainfall (needs an official district → sub-division table).
9. Have an agronomist review the 20 hardest benchmark cases. Label them expert-reviewed only after that has happened.
10. Record Kaggle and data.gov.in licence pages from a browser.

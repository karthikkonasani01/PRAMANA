# Final project completion report (final validation cycle, 2026-12-05)

**Release**
* Branch: `final-research-validation`.
* Tags: `final-validation-prereg` (pre-registration) and `final-research-validation` (final freeze).
* Hash list: `FREEZE_final_validation.json`.
* **The deployed system is the v2.3 release, unchanged.**

## 1. Weighted completion (original rubric)

A milestone score changed only where this cycle produced new evidence.

| Milestone | Weight | v2.3 release | Final | Evidence for the change |
|---|---:|---:|---:|---|
| Base paper study | 5 | 0.95 | 0.95 | |
| Dataset collection and verification | 15 | 0.90 | **0.95** | Post-2017 IMD rainfall and Tmax acquired (official, hash-verified); NASA POWER and SoilGrids provenance verified; unseen 2023-24 and 2024-25 official yields acquired. Still open: Kaggle and ECOCROP licences; DES 2023+ district data. |
| Preprocessing and integration | 10 | 0.95 | 0.95 | Crop-calendar alignment of the new data; leakage tests added |
| Base paper reproduction | 10 | 0.90 | 0.90 | MAE cause still unverified after H7–H11 |
| Enhanced ML model | 10 | 0.95 | 0.95 | Frozen; independent check MAPE 11.17% |
| Agronomic agents | 15 | 0.90 | 0.90 | Complete weather confirms no signal; expert review still blocked |
| Verification engine | 10 | 0.90 | 0.90 | Bounded optimisation found no improvement; root cause established |
| Comparative evaluation and robustness | 15 | 0.95 | 0.95 | Limited independent test added. Not raised further: 11 unreliable cases; not external validation of the whole scope. |
| Dashboard and website | 5 | 0.95 | 0.95 | Not touched (by instruction) |
| Research paper and documentation | 5 | 0.85 | 0.85 | Reports complete; manuscript not started (by instruction) |
| **Total** | 100 | 92.00% | **92.75%** | |

**Core research readiness**, excluding the website and manuscript or documentation milestones: 83.75 / 90 = **93.06%** (v2.3 release: 92.22%).

## 2. Reproducibility and tests

| Item | Result |
|---|---|
| Test suite | **190 passed** (182 previous + 8 new: data hashes, leakage of normals, crop-calendar alignment, UPAg compatibility rule, selection outcome, frozen-risk reproduction, frozen-file hashes, pre-registration order) |
| Release audit (all quoted v2.3 values) | 30 / 30 PASS |
| Frozen code, models, configs, web app | Identical to `v2.3-release` |
| New data reproducibility | IMD cell map rebuilt byte-identically; every browser transfer hash-checked (IMD 28/28 years, 56 raw-file hashes, UPAg table) |
| Platform | Linux, Python 3.11.9, locked versions. **Windows PC not tested:** no shell on that machine in this session (BLOCKED; commands are in `docs/final/FINAL_TEST_AND_REPRODUCIBILITY_REPORT.md`). |

**Commands**

```
python scripts/39_imd_gridded_features.py
python scripts/40_final_verifier_validation.py
python scripts/41_base_paper_mae_extra.py
python scripts/42_upag_compatibility.py
python scripts/43_independent_2023_2024.py     # one-time; verifies frozen hashes first
python -m pytest -q
python scripts/37_release_audit.py
```

The browser acquisition code is in `scripts/browser/`.

## 3. Status by category

| Category | Content |
|---|---|
| **Completed** | Data pipeline incl. official post-2017 weather; M6-H; conformal interval; 4 agents; v2.3 verifier; claim verification; API and web app; frozen evaluations; **pre-registered independent evaluation 2023–25**; provenance verification; 190 tests |
| **Negative findings** (publishable) | No verifier alternative beats v2.3 (8 candidates); weather adds nothing even when complete and official; unreliable predictions are unannounced shocks (91%) that history and state weather cannot rank (within-shock AUROC 43.6); M6-H ≈ 3-year mean on 2023–25; base-paper MAE not reproducible under 11 hypotheses |
| **Documented limitations** | State level only; 5-crop, major-state independent test; risk-score labels for unsupported patterns; claim plausibility score; threshold drift under event-rate change; DES vs UPAg definitional discrepancies |
| **Genuine blockers** | Kaggle and ECOCROP licences; DES 2023+ district data (portal unreachable; API needs an account); expert agronomic review; Windows execution |

## 4. Conference-focused research readiness

**Contribution and evidence**

| Contribution | Evidence |
|---|---|
| Base-paper leakage critique | Reproduced |
| Temporally valid predictor | Untouched 2018–22 test, plus 2023–25 check |
| Calibrated, abstaining verification framework with a root-caused failure mode (v2.2 → v2.3) | — |
| Honest characterisation of the verification ceiling | Shock analysis |
| Limited independent evaluation | 2023–25 |

**Experimental completeness for a conference paper:** sufficient.
* Development, benchmark and independent periods.
* Ablations, learning curves, a bounded model comparison with paired confidence intervals.
* Calibration and risk-coverage analysis.
* Reproducibility.

**Positioning**
* A verification **framework with documented limits**, not an accurate anomaly detector.
* The headline metrics should be the protected ones (A2, A4, A7, A9, A11).
* The verifier targets should be reported as not met, with their root cause (A12).

## 5. Conclusions

* **Should the final candidate replace v2.3?** There is no replacement: v2.3 is retained unchanged, because no candidate met the pre-specified rule.
* **Do critical defects remain?** No. None found in data integrity, leakage, implementation or reproducibility.
* **Can manuscript preparation begin?** **Yes.**
  * Use only `docs/final/FINAL_SUPPORTED_RESEARCH_CLAIMS.md` §A.
  * Describe 2018–2022 as an untouched test for the predictor, interval and claim mode, and as a previously inspected benchmark for the v2.3 verifier.
  * Describe 2023–25 as a limited, pre-registered independent evaluation.
  * Do not claim external validation, real-world anomaly detection, model-agnostic superiority, perfect calibration or expert-approved thresholds.
* **Development stops here.** The project is frozen at tag `final-research-validation`.

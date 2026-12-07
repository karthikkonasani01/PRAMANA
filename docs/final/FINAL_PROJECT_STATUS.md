# Final project status: PRAMANA v2.3 research release (2026-12-05)

**Release**
* Branch `release-v2.3`, tag `v2.3-release`.
* Hash list: `FREEZE_release_v23.json`.
* No further development version is planned.

## 1. Relation to the base paper

| Component | Role | Status |
|---|---|---|
| Base-paper algorithm reproduction (Hoque et al., IEEE Access 2024): YGBR / YK-NN / YMLR on the Kaggle data | Starting point and critique | Done. Row counts and R² reproduced; random-split leakage shown; published MAE not reproduced. |
| Gradient-boosting baselines (M3 base-paper inputs, M5 v1 enhanced HGB) | Baselines for the Indian state data | Done; superseded as predictors |
| **M6-H** (3-year mean + ridge on history dynamics) | Final predictor | Frozen since v2.2; untouched-test R² 96.59%, MAPE 11.28% |
| **PRAMANA agronomic verification framework** (four agents, Part A vetoes, calibrated risk, interval check, abstention) | The project's contribution | v2.3 frozen; claim mode unchanged from v2.2 |

**PRAMANA extends the base paper.** It keeps the same forecasting problem with weather inputs, reproduces the base paper's method, shows why its evaluation over-states accuracy, and adds temporally valid prediction plus verification.

**Model-agnostic claim: not supported.**
* The v2.3 verifier is fitted to M6-H's errors.
* Only the v1 engine was ever evaluated on two GBR predictors (2012–14). On the base-paper GBR, accepted-subset MAPE fell from 31.1% to 20.3%, but at only 21% coverage. On the enhanced GBR it fell from 16.4% to 15.3%.
* That is not evidence for v2.3, so no cross-predictor experiment is made mandatory. Future work if the manuscript wants that claim.

## 2. Completion (original weighted rubric)

Only milestones with new evidence changed.

| Milestone | Weight | Before (v2.3) | Release | Evidence |
|---|---:|---:|---:|---|
| Base paper study | 5 | 0.95 | 0.95 | |
| Dataset collection and verification | 15 | 0.90 | 0.90 | Manifest finalised; licences documented; blockers unchanged |
| Preprocessing and integration | 10 | 0.95 | 0.95 | |
| Base paper reproduction | 10 | 0.90 | 0.90 | |
| Enhanced ML model | 10 | 0.95 | 0.95 | |
| Agronomic agents | 15 | 0.90 | 0.90 | |
| Verification engine | 10 | 0.90 | 0.90 | Terminology defects fixed; performance unchanged |
| Comparative evaluation and robustness | 15 | 0.95 | 0.95 | |
| Dashboard and website | 5 | 0.95 | 0.95 | |
| Research paper and documentation | 5 | 0.80 | **0.85** | Consolidated paper-ready evidence, model specification, claims register; manuscript not started |
| **Total** | 100 | **91.75%** | **92.00%** | |

Excluding the website and documentation milestones: 83.00 / 90 = **92.22%**, unchanged. Release work touched only the documentation milestone.

## 3. Status by category

| Category | Status |
|---|---|
| **Completed research implementation** | Data pipeline (verified sources only), base-paper reproduction, M6-H, conformal interval, 4 agents, v2.3 verifier, claim verification, API and web app, frozen evaluations, 182 tests, clean-environment and tag-based reproduction |
| **Negative findings** | AUROC ≈ 73–78 (target 80 not reached); FLAG recall 10.7%; false acceptance 52% (target 40% not reached); weather and soil add nothing at state level; complex verifiers not better; calibration shifts across error regimes |
| **Documented limitations** | State-level only; no rainfall after 2017; limited soil evidence; risk-score labels for unsupported patterns; claim plausibility score; predictor-specific verifier |
| **Genuine blockers** | No untouched v2.3 evaluation; Windows PC untested; NASA POWER and SoilGrids unverified (excluded); Kaggle and ECOCROP licences unverified; no expert review |

## 4. Decision

* **The core research implementation is COMPLETE for its evaluated scope.** The audit found no remaining data-integrity, leakage, implementation or reproducibility defect.
* **Development stops here.** Below-target AUROC and false acceptance are reported as negative findings, not as reasons to continue.
* **Manuscript preparation CAN BEGIN.** It must:
  * use only `docs/final/FINAL_SUPPORTED_RESEARCH_CLAIMS.md` §A;
  * describe 2018–2022 as an untouched test for the predictor and claim mode (v2.2 freeze), but a **previously inspected benchmark for the v2.3 verifier**;
  * report the negative findings and the protocol disclosures;
  * claim no 100% accuracy, perfect calibration, external validation or universal superiority.

**Before any public data release:** do not redistribute the Kaggle and ECOCROP raw files (unverified licences), and run the Windows test commands.

## 5. Document map

| Need | File |
|---|---|
| Results for the paper | `docs/final/PAPER_READY_RESULTS_V23.md` |
| Exact methods | `docs/final/FINAL_MODEL_SPECIFICATION.md` |
| What may be claimed | `docs/final/FINAL_SUPPORTED_RESEARCH_CLAIMS.md` |
| Limitations and future work | `docs/final/FINAL_LIMITATIONS_AND_FUTURE_WORK.md` |
| Data | `FINAL_DATASET_MANIFEST.csv`, `docs/final/FINAL_DATASET_VERIFICATION.md` |
| Tests and reproduction | `docs/final/FINAL_TEST_AND_REPRODUCIBILITY_REPORT.md` |
| Audit | `docs/final/FINAL_RESEARCH_RELEASE_AUDIT.md` |
| v2.3 details | `VERIFICATION_*.md`, `docs/verification_v2.3/V2_2_VS_V2_3_VERIFICATION_RESULTS.md` |

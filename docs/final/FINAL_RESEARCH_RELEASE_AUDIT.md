# Final research release audit: PRAMANA v2.3

**Scope.** Limited release corrections, recomputation of all quoted figures, protocol and data checks. No model was trained and no threshold changed.

**Auditor.** The AI agent that developed the system. This is **not** a human-independent audit. An external technical review has separately reconstructed the v2.3 logistic verifier (2,485 + 761 cases) and reproduced its coefficients, thresholds and risks.

**Evidence:** `scripts/37_release_audit.py` → `reports/tables/release/audit_checks.csv` (30/30 PASS), `audit_values.json`.

## 1. Defects addressed in this release

| # | Defect | Severity | Correction | Effect on decisions | Test |
|---|---|---|---|---|---|
| R1 | Claimed-value risk labelled a calibrated probability (`np.where(claim, True, supported)`), although the risk model was trained on model-prediction errors | Material (interpretation) | Now `False`, with `risk_type` = "claim plausibility score (not a calibrated probability)"; API wording and web-app label updated | None: 1,934 saved claim decisions identical | `test_claim_risk_is_never_labelled_a_calibrated_probability` |
| R2 | A submitted value exactly equal to the model prediction was inferred to be a model prediction (claims were detected only by candidate ≠ prediction), so it was decided by the prediction policy despite being "user supplied" | Minor (edge case; 0 of 1,934 saved claims affected) | The pipeline passes `candidate_is_claim`; such a value follows the documented claim rule (interval position z = 0) | None on saved data; edge case now consistent | `test_submitted_value_equal_to_prediction_is_a_claim`, `test_explicit_claim_flag_in_batch_tables` |
| R3 | Unsupported evidence patterns not clearly separated from calibrated probabilities in batch outputs | Documentation | `risk_type` column: calibrated probability / risk score / claim plausibility score. Abstention alternative documented (`docs/final/FINAL_LIMITATIONS_AND_FUTURE_WORK.md` §4). **Policy not changed after the benchmark.** | None | `test_prediction_risk_labels` |
| R4 | `PAPER_READY_RESULTS.md` described v2.1 | Documentation | Replaced by `docs/final/PAPER_READY_RESULTS_V23.md`. The v2.1 text is archived as superseded; script 13 now writes there. | None | — |
| R5 | Methods references (Platt scaling, normalised conformal, ACI, risk-coverage) missing from the verified bibliography | Documentation | 4 entries added after verification (27 total) | None | — |

## 2. Recomputed figures (all PASS against the quoted values)

| Group | Recomputed |
|---|---|
| **Prediction** (2018–22, 1,020) | R² 96.586581%, MAPE 11.277766%, MAE 0.508781, RMSE 1.188399 |
| **Verification** (v2.3) | AUROC 73.461728%, AUPRC 24.027596%, false acceptance 52.000%, false rejection 2.534854%, FLAG recall 10.666667%, non-acceptance recall 48.000%, coverage 79.705882%, accepted MAPE 8.989477%, unreliable among accepted 4.797% |
| **Submitted values** | Entry errors accepted 0.218818% / flagged 88.293217%; genuine yields flagged 2.647059% |
| **Patterns** | 917 supported, 103 unsupported, 23 unsupported accepted (2 of them unreliable) |

## 3. Integrity checks

| Check | Result |
|---|---|
| Data integrity: development data ≤ 2017; final extracts SHA-checked; no label modified | PASS |
| Leakage: risk features never use the actual yield (test); predictor and verifier trained only on ≤ 2017; v2.2 extract committed after the v2.2 freeze (v2.2 audit) | PASS |
| Implementation: current engine = frozen benchmark decisions; claim decisions = v2.2; predictor unchanged | PASS |
| Reproducibility: v2.2 final test from its tag, v2.3 benchmark from its tag, and v2.3 refit all identical | PASS |
| Freeze history: both v2.3 freeze attempts and the amendment preserved; all tags present | PASS |
| Protocol statement: 2018–2022 is a **previously inspected** benchmark for v2.3; no external validation is claimed | PASS (stated in every v2.3 document) |

## 4. Classification of open items

| Category | Items |
|---|---|
| **Completed research implementation** | Base-paper reproduction and critique; M6-H predictor; normalised conformal interval; four agents; v2.3 verifier; claim verification; frozen, reproducible evaluation pipeline; 182 tests |
| **Negative findings** (valid results, publishable as such) | Verification AUROC ≈ 73–78; FLAG recall 10.7%; no gain from weather or soil; GBR and missingness augmentation not better than logistic; conformal-width check not significantly worse on ranking; calibration does not transfer across error regimes; base-paper accuracy reflects leakage |
| **Acceptable documented limitations** | State-level only; no rainfall after 2017; soil limited to user tests; unsupported-pattern risks labelled scores; claim risk is a plausibility score; synthetic entry-error typology; predictor-specific verifier; heat checks advisory; KNOWN-1 (v1 table only) |
| **Genuine unresolved blockers** | (1) No untouched evaluation of v2.3. (2) Windows PC not tested. (3) NASA POWER and SoilGrids provenance unverified (excluded). (4) Kaggle and ECOCROP licences unverified (do not redistribute those files). (5) No expert agronomic review. |

**None of the blockers is a data-integrity, leakage, implementation or reproducibility defect in the evaluated primary system.** They limit the claims, which `docs/final/FINAL_SUPPORTED_RESEARCH_CLAIMS.md` restricts accordingly, or limit distribution.

## 5. Audit verdict

* **Core research implementation: COMPLETE for its evaluated scope.** The scope is state-level Indian official yields, 8 crops, M6-H predictor, evaluated 1997–2022.
* **No critical defect remains.**
* **Manuscript preparation can begin,** restricted to the supported claims and with the protocol disclosures of `docs/final/PAPER_READY_RESULTS_V23.md` §10.

# Limitation resolution matrix (final validation cycle)

**Status values**
* **RESOLVED:** the limitation no longer applies.
* **IMPROVED:** it is reduced, or now better evidenced.
* **UNCHANGED:** investigated; it remains, and the cause is documented.
* **BLOCKED:** it needs something unavailable here.

The original list is `docs/final/FINAL_LIMITATIONS_AND_FUTURE_WORK.md` (v2.3 release).

| # | Limitation (v2.3 release) | Cause | Attempted in this cycle | Evidence | Status |
|---|---|---|---|---|---|
| D-1 | No rainfall after 2017 | IMD sub-divisional release ends in 2017 | Downloaded official IMD 0.25° gridded rainfall and 1° Tmax for 1997–2024 in the browser; reduced to state × season; hash-verified | `data/external/imd_gridded/`, `scripts/39`, agreement r 0.87–0.96 | **RESOLVED** (data now exist; not inserted into the frozen system, see V-6) |
| D-2 | NASA POWER provenance unverified | Re-download was blocked | Rebuilt from the live API v2.10.1 | 13,858 / 13,860 values identical | **RESOLVED** (still excluded: no measured benefit) |
| D-3 | SoilGrids provenance unverified and flagged | Re-download blocked; REST pause | Rebuilt from the live REST API | Byte-identical SHA-256 | **RESOLVED** (still excluded) |
| D-4 | Kaggle / ECOCROP licences unverified | Licence pages not captured | None possible from here without a sign-in | — | **BLOCKED** (manual instructions in `docs/final/FINAL_DATASET_VERIFICATION.md` §4) |
| D-5 | Soil evidence limited to user soil tests | No time-varying soil data | Not addressable: SoilGrids is static and Soil Health Card covers 2023–25 only | — | **UNCHANGED** (scope) |
| D-6 | Official yields can be wrong | Revisions and definitions | Compared two official sources (DES vs UPAg) | 34 / 462 records differ by > 15% | **IMPROVED** (quantified, documented) |
| E-1 | No untouched evaluation of v2.3 | 2018–2022 inspected during design | Acquired official 2023-24 and 2024-25 yields (UPAg); pre-registered (tag `final-validation-prereg`); evaluated the frozen release once | 132 records; AUROC 79.6 (70.2–88.9); MAPE 11.17%; coverage 84.1% | **IMPROVED.** A real independent test now exists, but it is small (11 unreliable cases), covers major states and 5 crops, and its series were chosen for agreement with the panel. It is not external validation of the whole scope. |
| E-2 | DES 2023+ district data | Portal did not load; UPAg API needs an account | Two navigation attempts; API inspected | — | **BLOCKED** (manual steps documented) |
| V-1 | Verifier AUROC 73.5 (target 80) | Unannounced yield shocks (91% of errors) not foreseeable from history or state weather | Bounded comparison of 8 candidates; diagnostics | Best ΔAUROC +0.43 (−0.14, 1.01); within-shock AUROC 43.6 | **UNCHANGED** (root cause identified; negative finding) |
| V-2 | False acceptance 52% (target 40%) | Same cause, plus threshold drift as the event rate falls from 12.9% to 7.4% | Cost-sensitive learning; tuned class weights; matched operating points | Matched false acceptance unchanged. 38.7% would be reached at 70% coverage on 2018–22, but that is post hoc and **not adopted**. | **IMPROVED** (post-validation Package A: pre-registered coverage policy, share 0.74 chosen on 2008–17; FA 52.0 → 41.3 on 2018–22, 63.6 → 27.3 on 2023–25; optional batch setting) |
| V-3 | FLAG recall 10.7% (target 30%) | FLAG is capped at 5% false rejection; shocks are not separable | K2 tuned LR gave +6.7 (−4.2, +12.5) on the benchmark, not significant | `bench_bootstrap_vs_V3.csv` | **UNCHANGED** |
| V-4 | Non-acceptance recall 48% (target 60%) | Same as V-2 | Coverage policy (Package A) | 48.0 → 58.7 (2018–22); 36.4 → 72.7 (2023–25) | **IMPROVED** |
| V-5 | False rejection 2.53% (target ≤ 5%) and coverage 79.7% (target ≥ 70%) | — (targets met) | Protected | Independent test: false rejection 3.8%, coverage 84.8% | **MET; protected** |
| V-6 | Weather and soil add nothing to the verifier or agents | No state-level signal | Complete verified IMD weather tested (E1, E2); correlation of shocks with rainfall and heat | ΔAUROC +0.11 / −0.17 (CIs include 0); r(shock, rainfall departure) = 0.02 / 0.00 | **UNCHANGED** (now a confirmed negative finding with complete data) |
| V-7 | Unsupported evidence patterns (103 cases) | Little calibration data | Already documented (V6 abstention, not adopted) | — | **UNCHANGED** (labelled "risk score") |
| V-8 | Claim risk is a plausibility score | No labelled real claims | Independent test of claim mode | Entry errors flagged 91.1%, accepted 0%; genuine yields flagged 0.8% | **IMPROVED** (claim mode confirmed on unseen data; still not a calibrated probability) |
| V-9 | Real entry-error rate unknown; synthetic typology | No labelled real errors | Cross-source discrepancies analysed separately from synthetic errors | Claim mode: 20 ACCEPT, 12 REVIEW, 2 FLAG of 34 discrepancies; they are persistent definitional differences | **IMPROVED** (now known: the history-based claim check does not detect persistent definitional discrepancies; no real-world anomaly-detection claim) |
| V-10 | Calibration does not transfer across error regimes | Event-rate shift | Adversarial validation; per-year analysis | Shift AUROC 76.0; independent test ECE 0.03 (mean risk 0.11 vs observed 0.08: conservative) | **UNCHANGED** (characterised) |
| P-1 | M6-H gain over history is small | Information limit | Independent check | 2023–25: M6-H MAPE 11.17 vs 3-year mean 11.36 vs persistence 12.65 | **UNCHANGED** (negative finding confirmed) |
| P-2 | Base-paper MAE not reproduced | Unknown | H7–H11 (training MAE, test fraction, duplicates, scaling, encoding) | No hypothesis gives a constant ratio near 1 | **UNCHANGED** (cause UNVERIFIED after 11 hypotheses) |
| P-3 | Cross-predictor (model-agnostic) verification | Verifier fitted to M6-H | Reviewed existing evidence; no new predictor trained (the brief forbids retraining) | v1 engine on 2 GBR predictors only | **UNCHANGED** (no model-agnostic claim) |
| I-1 | Interval under-covers in shock years and with fewer than 3 history points | Exchangeability | Independent check | 2023–25 coverage 84.1% (nominal 80%) | **UNCHANGED** (holds on unseen data) |
| A-1 | Heat thresholds advisory (monthly data only) | No daily Tmax | Daily IMD Tmax now available; heat-day features computed (≥ 35 / 34 / 40 °C, literature thresholds) | Heat-day anomalies uncorrelated with shocks (r −0.08 / −0.01) | **IMPROVED** (data exist; agent thresholds not changed, which would need expert review) |
| L-7 | No expert agronomic review | No agronomist available | Listed the thresholds that need review: crop Tmax / Tmin ranges (ECOCROP), heat thresholds 35 / 34 / 40 °C, rainfall-deficit stress levels, implausible-yield ceilings per crop | — | **BLOCKED** (expert approval never fabricated) |
| S-1 | Not executed on the Windows PC | No shell on that machine in this session (the desktop app was reachable for the browser only) | — | — | **BLOCKED** (commands in `docs/final/FINAL_TEST_AND_REPRODUCIBILITY_REPORT.md`) |
| S-2 | Scope: state level only | Data | Not expanded (by instruction) | — | **UNCHANGED** (scope) |

**Summary of 26 items**

| Status | Count | Items |
|---|---:|---|
| RESOLVED | 3 | D-1, D-2, D-3 |
| Targets met and protected | 1 | V-5 |
| IMPROVED | 5 | D-6, E-1, V-8, V-9, A-1 |
| UNCHANGED, each with an identified cause | 13 | D-5, V-1 – V-4, V-6, V-7, V-10, P-1 – P-3, I-1, S-2 |
| BLOCKED | 4 | D-4, E-2, L-7, S-1 |


**Post-validation update (Package A / B):**
* V-2 and V-4 → IMPROVED by the coverage policy. AUROC (V-1) and FLAG recall (V-3) are unchanged.
* New item **B-1, advance-estimate evidence → BLOCKED:** historical state-wise advance estimates are not publicly available (`docs/final/POST_VALIDATION_EXPERIMENTS_REPORT.md`).

# Scientific correction register (awaiting author approval)

None of these corrections is applied in `main.tex` / `PRAMANA_manuscript.pdf`.
All of them are applied in `main_with_corrections.tex` / `PRAMANA_manuscript_with_corrections.pdf`, which is also exactly six pages. To fit them, that version omits six sentences that were added in this round; those sentences are listed at the end of this file. No original content is removed from either version.

Each item was checked against the saved results or the code, without retraining.

| # | Location | Current text | Finding (evidence) | Proposed text | Severity |
|---|---|---|---|---|---|
| C1 | III-G, metric definitions | "Cases with 0.15 < e ≤ 0.30 are excluded from ranking metrics." | **Incorrect.** The reported AUROC/AUPRC treat borderline cases as not unreliable. Recomputed from `v23_regression/cases_model_predictions.csv.gz`: v2.3 AUROC 73.46 with borderline included as negatives (reported) vs 76.53 with them excluded; v2.2 74.12 vs 77.37; 2023–25 79.56 vs 83.96. `scripts/43` and `scripts/40` call `roc_auc_score` on all cases, and the spec trains the risk model on "all cases (reliable, borderline and unreliable)". FR uses reliable cases only (2.53% reproduced with e ≤ 0.15; it would be 3.28% over all non-unreliable cases), so the FR definition in the paper is correct. | "AUROC and AUPRC compare unreliable cases with all other cases, so borderline cases (0.15 < e ≤ 0.30) count as not unreliable; they are excluded only from FR." | **High** (methods statement contradicts the reported numbers) |
| C2 | III-F, submitted-value rule | "ACCEPTED only if z ≤ 1, evidence is sufficient and no warning applies." | **Incomplete.** `docs/final/FINAL_MODEL_SPECIFICATION.md` §5: ACCEPT also requires claim plausibility ≤ 0.134 (the v2.2 τ_accept), and the warning is specifically the Historical warning. | "…sufficient, no Historical warning applies and its plausibility score is at most 0.134." | Medium |
| C3 | Eq. (7) | ¬warning | Same as C2: only a Historical warning blocks ACCEPT. | ¬Hist. warn. | Low |
| C4 | III-F after Eq. (6); IV-C first sentence | "Platt-calibrated logistic risk"; "The calibrated v2.3 risk averaged 12.0%…" | **Terminology.** The risk is labelled a calibrated probability only for the supported evidence pattern (≥ 3 earlier records, last-year and district history): 917 of 1,020 benchmark and 112 of 132 independent records (`risk_is_calibrated_probability`, `v23_risk_type`). The other 103 and 20 are "risk scores". The 12.0% average includes them. On the 917 supported records: mean risk 10.97% vs 6.54% observed. Submitted values already carry "plausibility score, not a calibrated probability", which is correct. | Add one sentence after Eq. (6) defining when r is a calibrated probability; IV-C: "The v2.3 risk averaged 12.0%… on the 917 records where it is a calibrated probability it averaged 11.0% against 6.5% observed." | Medium |
| C5 | IV-C, IV-D, Conclusion, Fig. 3 caption | "pre-registered" coverage policy; "evaluated once on this period" | **Chronology overstated.** Git shows `policyA-prereg` (commit 8c08afc, 2026-12-05 17:57:05 +0530) holds the selection rule, chosen share 0.74 from 2008–2017, evaluation script and adoption rule. The evaluation commit 0604379 followed at 18:01:00. The order is documented, but v2.3 outcomes on both 2018–22 and 2023–25 had already been seen. The saved results label the period "independent 2023-25 (second use)". FA 41.33 / 27.27, coverage 68.82 / 69.70 and the CIs reproduce from `policyA_results.csv`. | "committed before evaluation, although v2.3 outcomes for both test periods were already known"; "in a second use of this period"; "a coverage policy fixed on development years" | **High** (protocol claim) |
| C6 | Abstract, Discussion (author decision, no text drafted) | "Platt-calibrated logistic risk model" in the abstract | Acceptable once C4 is applied in the body. Optionally change it to "a Platt-calibrated logistic risk model (calibrated for records with sufficient history)". | — | Low |

## Checked and confirmed (no change needed)

| Item | Result |
|---|---|
| 195 tests | `pytest -q` on the current repository: **195 passed**. The final-research-validation release had 190; the post-validation package added 5 (`tests/test_coverage_policy.py`). The paper describes the current code, so 195 is correct. |
| Coverage policy numbers | 2018–22: FA 41.33%, coverage 68.82%, FR 2.53% (unchanged); 2023–25: FA 27.27%, coverage 69.70%. Rule: largest share with development FA ≤ 35% and share ≥ 0.60, giving 0.74 (`policyA.json`). |
| Benchmark FR, FA, coverage | 2.53, 52.00, 79.71 reproduced from frozen-engine decisions. |
| Conformal quantile | `calibrate_normalized` uses the ⌈0.8(n+1)⌉/n quantile with method="higher", matching the text. |
| Non-calibrated coverage | 63.3% of 49 records, recomputed. |
| Agent ablation (added text) | `diag_ablation.csv`: none 79.45; without Historical agent 79.10; without Crop Requirement 79.52; deviations only 75.15. |
| Figure values | Fig. 3/4 numbers match `figure_data.json` (frozen engine). The bottleneck report's top-quartile FA of 31% used refit V3; the paper's 33% uses the frozen engine and is internally consistent. |
| Notation | δ for the ridge residual and u for the unreliable indicator (fixed in the previous round); no symbol reused. |

## Unresolved declaration items (not fabricated)
- Author contributions: placeholder.
- Funding: placeholder ("no funding is assumed").
- Conflicts of interest: placeholder.
- Repository link: placeholder.
- AI-use wording: placeholder pending the venue's policy.
- Guide's designation: removed from the author block together with its placeholder. The email is inserted. Add the designation only if the team wants it and confirms it.
- Guide's authorship eligibility: not verified by me. The team must confirm it.

## Added sentences omitted in the corrected version (to keep six pages)
1. Heat-day anomaly correlation (r = −0.01).
2. "Each output labels every input as official…; missing values are never imputed."
3. "Every external file was checked against a recorded SHA-256 hash."
4. "Untested but consistent with Section V, many shocks may reflect coverage, revision or definitional changes…"
5. "The coverage policy is a separate wrapper, so the frozen v2.3 decisions remain the default."
6. "FLAG recall is low for the same reason…"

---
## Status (2026-12-07): approved by the authors and applied

C1–C6 are applied in the final `main.tex` / `PRAMANA_manuscript_final.pdf`. The earlier additions-only version is kept in `archive/`.

Final-pass wording changes, made after approval to separate the frozen policy from the coverage policy and to avoid overstating validation:

| # | Location | Change |
|---|---|---|
| F1 | Abstract | "a logistic risk model (Platt-calibrated where history suffices)", which applies C6 |
| F2 | IV-C | "In a retrospective analysis outside the frozen v2.3 policy, a coverage-based policy…" |
| F3 | IV-D, Conclusion | "retrospective coverage policy" |
| F4 | Fig. 3 caption | "frozen v2.3 threshold policy" / "retrospective coverage policy" |
| F5 | Table V rows | "frozen v2.3 threshold" / "retrosp. coverage policy" |
| F6 | Table I, Fig. 1 caption | 2023–25 described as "pre-registered v2.3 test" instead of "used once", because the coverage policy was a second use of that period |
| F7 | III-E, Discussion | Two clauses from round-2 additions shortened to keep six pages. The removed clause ("agents' main value is in vetoes and explanations") is still stated in the Discussion. |

## Final check
- 6 pages.
- No overfull boxes and no undefined references. One harmless underfull line in III-B, caused by the long arrow chain.
- 8 equations, 5 tables, 4 figures, 1 algorithm and 23 references, the same counts as before the final pass.
- Emails correct.
- Only the five declaration placeholders remain.
- Fig. 3's internal legend still reads "v2.3 threshold policy" / "coverage policy (share 0.74)". The caption now makes the frozen-versus-retrospective distinction, so the figure was not regenerated.

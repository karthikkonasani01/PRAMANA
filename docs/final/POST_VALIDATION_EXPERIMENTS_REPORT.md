# Post-validation experiments: Work Packages A and B (2026-12-05)

> **Clarification (2026-12-08):** "pre-registered" in this report means that the selection rule and the share of 0.74 were committed (tag `policyA-prereg`) before the evaluation script was run. The v2.3 outcomes on 2018–2022 and 2023–2025 were already known at that time, and 2023–2025 was used for the second time. The paper therefore reports the coverage policy as a retrospective analysis outside the frozen v2.3 policy.

**Branch and tags**
* Branch `post-validation-experiments`, created from tag `final-research-validation`.
* Pre-registration tag `policyA-prereg`.
* Final tag `post-validation-experiments-final`.

**Frozen v2.3 release:** unchanged. The only code addition is the optional wrapper `pramana/engine/coverage_policy.py`, whose default mode reproduces v2.3 exactly (tested).

| Package | Result |
|---|---|
| A: coverage-based acceptance | **ADOPTED as an optional batch-verification setting.** It met all pre-registered criteria. |
| B: advance-estimate evidence | **BLOCKED at the feasibility step.** Historical state-wise advance estimates are not publicly available, so nothing was built or imputed. |

## Package A: coverage-based acceptance

### Method

| Step | What was done |
|---|---|
| A1–A2 | On development years 2008–2017 only, the forward-chained out-of-fold v2.3 risks were re-used (no retraining). Rule: largest accepted share X with development false acceptance ≤ 35% and X ≥ 0.60, giving **X = 0.74** (`scripts/44_policyA_select.py`, `reports/tables/post_validation/policyA_dev_curve.csv`). |
| A3 | `CoverageEngine(engine_v23, CoveragePolicy("coverage", 0.74, "year"))`. Within each year, model-prediction cases are ranked by v2.3 risk (vetoes rank last); a case is ACCEPTED only if eligible under v2.3 (sufficient evidence, no Historical warning, no veto, not FLAG) and inside the lowest-risk 74%. FLAG decisions, vetoes, risks, risk labels and submitted-value (claim) decisions are unchanged. 5 tests. |
| A4 | Rule and evaluation script committed and tagged `policyA-prereg` before evaluation. |
| A5 | One evaluation (`scripts/45_policyA_evaluate.py`), paired state-year cluster bootstrap (2,000 resamples). Threshold mode was checked to reproduce the frozen decisions exactly. |
| A6 | Adoption rule: 2023–25 false acceptance below v2.3, coverage ≥ 65%, false rejection ≤ 5%. |

### Results (differences are coverage policy minus v2.3, with 95% CI)

**Development 2008–2017 (selection data)**

| Measure | v2.3 | Coverage 0.74 |
|---|---|---|
| Coverage % | 69.2 | 67.7 |
| False acceptance % | 36.7 | 35.0 |
| Non-acceptance recall % | 63.3 | 65.0 |
| False rejection % | 5.36 | 5.36 |

**Benchmark 2018–2022** (previously inspected; reported only)

| Measure | v2.3 (frozen) | Coverage 0.74 | Difference (95% CI) |
|---|---|---|---|
| Coverage % | 79.7 | 68.8 | −10.9 (−13.1, −8.8) |
| False acceptance % | 52.0 | **41.3** | **−10.7 (−19.7, −3.0)** |
| Non-acceptance recall % | 48.0 | **58.7** | +10.7 (+3.0, +19.7) |
| False rejection % | 2.53 | 2.53 | 0 |
| Accepted MAPE % | 8.99 | 8.10 | −0.89 (−1.56, −0.40) |
| FLAG recall % | 10.7 | 10.7 | unchanged |

**Independent 2023–25** (132 records, 11 unreliable; second use of this period)

| Measure | v2.3 (frozen) | Coverage 0.74 | Difference (95% CI) |
|---|---|---|---|
| Coverage % | 84.8 | 69.7 | −15.2 (−21.8, −9.1) |
| False acceptance % | 63.6 | **27.3** | **−36.4 (−61.6, −10.0)** |
| Non-acceptance recall % | 36.4 | **72.7** | +36.4 (+10.0, +61.6) |
| False rejection % | 3.77 | 3.77 | 0 |
| Accepted MAPE % | 9.08 | 6.85 | −2.23 (−4.15, −0.80) |
| FLAG recall % | 9.1 | 9.1 | unchanged |

**Decision: ADOPTED.** All three criteria hold.
* On both later periods, false acceptance falls significantly and the accepted predictions are more accurate.
* The cost is about 11–15 points of coverage, meaning more cases go to REVIEW.
* Against the original targets, the coverage policy meets coverage ≥ 70% only approximately (68.8% / 69.7%). It meets false rejection ≤ 5%, and on 2023–25 it also meets false acceptance ≤ 40% and non-acceptance recall ≥ 60%.
* AUROC is unchanged by design, since the ranking is the same.

**How to state it**
* The policy improves the **operating point**, not the risk ranking.
* The evidence is weak to moderate:
  * 2018–22 had been inspected before the policy idea arose (`docs/verification_v2.3/VERIFICATION_PERFORMANCE_BOTTLENECK_REPORT.md`);
  * 2023–25 has 11 unreliable cases and was being used for the second time.
* The share itself was chosen on 2008–2017 only.

**Scope:** the rule needs a batch of cases (a year's records). Single-case verification (API) keeps the v2.3 threshold, which is still the default mode.

**Plumbing note:** the first run of `scripts/45` wrote the results table and then failed while saving the JSON decision file (a numpy boolean type). The cast was fixed and the deterministic script re-run; the numbers are identical.

## Package B: advance-estimate evidence

**B1 feasibility (UPAg, 2026-12-05, browser on the user's computer)**

| Source | Finding |
|---|---|
| Public state-wise APY reports (`statewiseapy` / `statewiseapy2`, `apymajorstates`, `stateprofile`) | One value per year: the **final** estimate for past years, and the advance estimate only for the current year (2026-27, 1st AE). Their filters have no estimate-stage selector. |
| Reports with an estimate-stage selector (`cwer`, `swer`, `cterwne`, `dft`) | Not in the public report catalogue; their data callbacks return HTTP 500 without a logged-in session |
| UPAg Open API | Requires a registered account (not created; that is the user's decision) |
| PIB press releases of advance estimates | Mainly national totals; any state tables are PDFs, not a series for 2010–2022 |

**Decision:** STOP, as the brief requires. No features were built and nothing was imputed.

**What would unblock it**
* A registered UPAg API account (source `dafw_state`, if it holds estimate stages), or
* DES archives of state-wise advance estimates for 2010–2024.

With either, `scripts/40`'s harness and the pre-specified rule (AUROC gain CI > 0; matched false acceptance not worse by > 2 points) can be run as written in the brief.

## Regression protection

| Check | Result |
|---|---|
| Tests | 195 passed (190 + 5 new) |
| `git diff tags/v2.3-release -- models configs frontend pramana` | only `pramana/engine/coverage_policy.py` added |
| Default `CoverageEngine` output | identical to `engine_v23.score_table` (test) |
| Threshold mode on 2023–25 | reproduces the frozen decisions (assert in `scripts/45`) |

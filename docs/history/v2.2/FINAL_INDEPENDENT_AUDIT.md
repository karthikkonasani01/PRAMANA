# Final audit of PRAMANA v2.2

## Independence statement

**This audit was performed by the same AI agent that developed v2.2.** It is therefore not independent in the human sense.

To limit self-grading, it relies on checks that do not depend on the author's summaries:

* **Recomputation.** `scripts/29_v22_audit.py` recomputes every headline number from the raw per-case files and checks the protocol from git history and file hashes. Output: `reports/tables/v22_final/audit_checks.csv`.
* **Clean environment.** A fresh clone ran in a fresh virtual environment built only from `requirements-lock.txt` (`docs/history/v2.2/FINAL_SOFTWARE_TEST_REPORT.md`).

**A human reviewer, ideally with agronomic expertise, should still review the work before publication.**

## 1. Automated checks (18 of 18 PASS)

| Check | Result | Value |
|---|---|---|
| All 58 frozen files unchanged since the freeze | PASS | 58/58 SHA-256 match |
| 2018–2022 extract first committed after the freeze tag | PASS | Freeze commit 04:34:15 IST; extract commit 04:40:48 IST (2026-12-02) |
| Development panel contains no year after 2017 | PASS | Maximum year 2017 |
| No development script (19–25) reads 2018–2022 | PASS | None |
| Risk model and thresholds fitted on years ≤ 2017 | PASS | Maximum year 2017 |
| Final n = 1,020, years 2018–2022 | PASS | 1,020 |
| M6-H MALE (reported 0.1077) | PASS | 0.10766 |
| Persistence MALE (reported 0.1170) | PASS | 0.11695 |
| Interval coverage (reported 86.1%) | PASS | 0.8608 |
| v2.2 AUROC (reported 74.12) | PASS | 74.121 |
| v2.2 false acceptance (reported 70.67%) | PASS | 70.667 |
| v2.2 false rejection (reported 0.51%) | PASS | 0.507 |
| Entry errors accepted (reported 0.22%) | PASS | 0.219 |
| Genuine yields flagged (reported 2.65%) | PASS | 2.647 |
| No-history cases never FLAG unless vetoed | PASS | 1,020 REVIEW |
| v2.1 false acceptance (reported 40.0%) | PASS | 40.0 |
| Deployed model holds no NASA or SoilGrids values | PASS | All missing |
| Deployed thresholds equal `engine_v22.yaml` | PASS | τ_flag 0.249374… |

## 2. Critical findings (ordered by importance)

1. **The v2.2 engine fails at its main job on the final test for model predictions.**
   * False acceptance is 70.7% (v2.1: 40.0%).
   * Unreliable among accepted is 6.0%, against a 7.4% base rate, so ACCEPT adds little information.
   * Cause: every 2018–2022 case lacks rainfall, which only 59 development cases did. The risk is then under-predicted (3.2% vs 7.4%) while τ_accept stays at the development base rate.
   * This is a **distribution-shift failure**, and the development evaluation could not reveal it. Any remedy needs a new untouched evaluation period, so it is not claimed here.
2. **FLAG recall fell** (final 6.7% vs v2.1 15.0%; development 22.1% vs 40.3%). Task 5's goal of improving FLAG recall was not met.
3. **The final test cannot evaluate the Weather agent or any weather-dependent behaviour**, because no compatible rainfall exists after 2017. The evaluation of those parts rests on development years.
4. **Three design iterations of the engine (v2.2a → b → c) were made on development data.**
   * Each was judged by the same pre-written adoption rule, and the third was a single, pre-stated threshold change.
   * Iterating on development data carries some selection optimism. That optimism is visible in the gap between development results (false acceptance 36%) and final results (71%).
5. **Development years include 2012–2017**, which were inspected in v1 and v2.1. This is allowed, since they are no longer a test, but it means development results are not independent evidence.
6. **The rule-sensitivity analysis held the risk model fixed.** The sigma floor also changes a risk-model input, and that effect was not measured.
7. **Metadata of 2018+ was read before the freeze:** row counts per year, units and the number of states. No yields or outcomes were read. This is disclosed for completeness.
8. **Labels are official yields, which can themselves be wrong.** v1's district review found estimated or implausible official records. Some "errors" of the verifier may be errors of the label.
9. **Data:**
   * NASA POWER and SoilGrids remain unverified. They are excluded, so this does not affect v2.2's results.
   * The Kaggle licence is unverified (used only for base-paper reproduction).
   * Post-2017 weather was unavailable.
10. **Platform:**
    * The Windows PC was offline throughout, so tests there are **BLOCKED**.
    * The clean-environment run was Linux only.
11. **No expert agronomic review.**
12. **KNOWN-1 (found by the clean reproduction):** a v2.2 change in shared code alters one v1-baseline comparison decision on regeneration. v2.1 and v2.2 are not affected. It is deferred because the fix touches a frozen file.

## 3. Strengths

* **A genuinely untouched final test with a verifiable freeze:** hash list, git tags and timestamps.
* **Every v2.2 input source is verified,** and nothing is imputed silently.
* **Every change was tested against a pre-written rule.** Failures are reported, including a failure on the final test.
* **Numbers recompute exactly** from per-case files, and the whole pipeline is scripted (`run_all.py` stages 00–26).

## 4. Audit verdict

| Area | Verdict |
|---|---|
| Implementation correctness | Sound (160 tests; recomputation matches) |
| Protocol integrity (freeze, no leakage into the final test) | Sound |
| Scientific claims | Supported as reported, **including the negative results**. v2.2 should not be described as a better verifier of model predictions than v2.1. |
| Readiness for publication | Not yet: needs human/expert review, Windows confirmation, and (for the failed component) a new untouched period |

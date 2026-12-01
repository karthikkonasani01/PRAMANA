# Final verification results (v2.2, Tasks 4, 5 and 7)

## Sources and protocol

**Sources**
* Development: `scripts/22_v22_oof_tables.py`, `scripts/23_v22_verifiers.py` → `reports/tables/v22/{risk_*,verifier_*,engine_*}.csv`
* Final: `scripts/26_v22_final_test.py` → `reports/tables/v22_final/`
* Figures: `reports/figures/v22/risk_calibration.png`, `risk_coverage.png`

**Labels.** Labels compare the candidate with the official yield:

| Label | APE (absolute percentage error) |
|---|---|
| Reliable | ≤ 15% |
| Borderline | 15–30% |
| Unreliable | > 30% |

**Metric definitions**
* **False rejection** = reliable cases FLAGGED / reliable cases.
* **False acceptance** = unreliable cases ACCEPTED / unreliable cases.
* **FLAG recall** counts FLAG only.
* **"Non-acceptance recall"** (FLAG or REVIEW) is labelled separately and is never presented as detection.

**Development protocol.** Forward chaining over evaluation years 2008–2017 (1,753 model predictions). Each year's risk models, thresholds and claim limits are fitted on 2004..Y−1 only. The same years also supply:
* 1,753 genuine official yields submitted as claims;
* 1,616 injected entry errors;
* 1,753 simulated no-history cases;
* 1,065 leave-one-state-out cases.

## 1. Task 4: what the risk value means

**The issue.** v2.1 fitted its classifier with `fitmask = lab != "borderline"`, `y = unreliable`. Its output therefore estimated **P(error > 30% | error is not 15–30%)**, but it was displayed as "the probability of an error above 30%".

On development cases that over-states the unconditional probability:

| Risk model (same features) | Event rate | Mean predicted | Brier | Log loss | ECE | AUROC | AUPRC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Conditional binary (v2.1) | 12.9% | **16.6%** | 0.1006 | 0.3359 | 0.0447 | **78.95** | 39.28 |
| Conditional + Platt recalibration on later folds | 12.9% | 13.5% | 0.0964 | 0.3267 | **0.0167** | 77.05 | 37.96 |
| Binary, all cases (APE > 30% vs ≤ 30%) | 12.9% | 12.5% | 0.0952 | 0.3227 | 0.0250 | 78.34 | 39.33 |
| **Three-class, P(unreliable) (selected)** | 12.9% | 12.5% | **0.0948** | **0.3208** | 0.0230 | 78.59 | **39.85** |

**Why three-class**
* It has the best Brier score, log loss and AUPRC.
* It is calibrated to the unconditional event.
* It is justified because it uses the borderline cases instead of discarding them.

**Ranking.** It ranks 0.36 AUROC points below the conditional model (CI −0.92 to 0.14).

**Terminology updated in the API and web app:**
* The label is now "estimated chance of a >30% error".
* The definition states "three-class logistic model on all rolling-origin cases 2004–2017; calibrated, not a guarantee".

**Final test.** The risk was **under-predicted**: mean 3.2% against an observed 7.4% (Brier 0.0655, ECE 0.042). Section 4 explains why.

## 2. Task 5: verifier comparison, development 2008–2017

### Ranking (APE > 30% vs ≤ 30%)

| Verifier | AUROC | AUPRC | AUROC (reliable vs unreliable) |
|---|---:|---:|---:|
| Rules only (10 × critical + warnings) | 56.19 | 17.28 | 56.57 |
| Conformal only (interval width) | 67.93 | 24.66 | 71.87 |
| Historical only | 73.50 | 29.01 | 76.44 |
| Single logistic, conditional (v2.1 V7) | 78.95 | 39.28 | 82.67 |
| Single logistic, three-class (v2.2) | 78.59 | 39.85 | 82.24 |
| v2.1-structure hybrid (vetoes + conditional risk) | 78.95 | 39.28 | 82.67 |
| **v2.2 hybrid (vetoes + three-class risk)** | **78.59** | **39.85** | 82.24 |

| v2.2 hybrid AUROC minus | Difference | 95% CI |
|---|---:|---|
| Historical only | +5.00 | 1.42 to 8.55 |
| Conformal only | +10.67 | 5.57 to 16.24 |
| Rules only | +22.36 | 18.22 to 26.43 |
| v2.1-structure hybrid | −0.36 | −0.92 to 0.14 |

**Agronomic vetoes add no ranking.** In development the vetoes never fire on the model's own predictions, so hybrid = single logistic.

### At matched operating points

False rejection 5%, acceptance coverage 69% (the v2.2 engine's):

| Verifier | FLAG % | FLAG recall | FLAG precision | Unreliable among accepted | Accepted MAPE |
|---|---:|---:|---:|---:|---:|
| Historical only | 8.0 | 23.5% | 37.6% | 6.8% | 11.3% |
| Conformal only | 9.5 | 22.6% | 30.7% | 8.7% | 11.5% |
| Rules only | 8.9 | 19.5% | 28.2% | 11.5% | 14.0% |
| Single logistic (v2.1 / v2.2) | 12.2 / 11.4 | 40.3 / 37.6% | 42.5 / 42.7% | 6.0 / 5.9% | 10.4% |

### Deployable engines with their own thresholds

| | v2.1 structure | v2.2a | v2.2b | **v2.2c (adopted)** |
|---|---:|---:|---:|---:|
| Accept / review / flag % | 65.0 / 22.7 / 12.3 | 70.5 / 25.6 / 3.9 | 69.0 / 24.1 / 7.0 | **69.0 / 21.9 / 9.1** |
| False rejection | 5.19% | 1.65% | 3.79% | **5.03%** |
| False acceptance | 28.3% | 38.1% | 36.3% | 36.3% |
| Unreliable among accepted | 5.6% | 7.0% | 6.8% | 6.8% |
| FLAG precision / recall / F1 | 42.3 / 40.3 / 41.3 | 34.8 / 10.6 / 16.3 | 33.6 / 18.1 / 23.6 | 31.3 / 22.1 / 25.9 |
| Non-acceptance recall (FLAG or REVIEW) | 71.7% | 62.0% | 63.7% | 63.7% |
| Accepted MAPE (all 15.4%) | 10.1% | 11.5% | 11.2% | 11.2% |
| Genuine official yields: accept / review / flag | 46.8 / 25.4 / **27.8** | 66.5 / 28.9 / 4.6 | 50.4 / 45.0 / 4.6 | **50.4 / 45.0 / 4.6** |
| Injected entry errors: accept / review / flag | 0.19 / 0.56 / 99.3 | 1.11 / 12.1 / 86.8 | 0.25 / 13.0 / 86.8 | **0.25 / 13.0 / 86.8** |
| No local history: review / flag | 0 / **100** | 100 / 0 | 100 / 0 | **100 / 0** |
| State unseen by model, history kept: review / flag | 84.8 / 15.2 | 100 / 0 | 89.8 / 10.2 | 87.2 / 12.8 |

### Design iterations

Each candidate was judged by the same adoption rule, fixed in `scripts/23_v22_verifiers.py` before the first run:

| Candidate | Change | Result |
|---|---|---|
| **v2.2a** | Abstained whenever the interval was not calibrated | **Failed 2 of 5 checks:** entry errors accepted +0.9 points; the AUROC CI crossed −1 |
| **v2.2b** | Abstains only without any local history; claim needs low risk too; three-class risk | **Passed** |
| **v2.2c** | v2.2b with τ_flag set on reliable cases *eligible* for a risk FLAG, so the 5% false-rejection target applies to the population it governs | **Passed;** FLAG recall rose from 18.1% to 22.1% at 5.0% false rejection. Adopted, and iteration stopped |

### Does combining statistics and agronomy help at matched rates?

* **Predictions: no.** The statistical risk carries the ranking.
* **Claims: yes.** Combining the conformal interval position, the error-risk check and the Historical/Part A evidence cut genuine official yields flagged from 27.8% to 4.6%, with entry errors accepted roughly unchanged (0.19% → 0.25%).

### FLAG recall

FLAG recall was **not** improved (40.3% → 22.1%) for two reasons:

* **Abstention.** 78 real development cases with no earlier record (56% unreliable) now get REVIEW instead of FLAG, as Task 7 requires.
* **Genuine claims.** The claim rule no longer flags them.

## 3. Task 7: unseen regions and missing data (development)

| Group | n | Unreliable | v2.1 structure: accept / review / flag | v2.2c: accept / review / flag |
|---|---:|---:|---|---|
| Rainfall observed | 1,694 | 13.2% | 65.5 / 22.2 / 12.3 | 69.6 / 21.2 / 9.2 |
| Rainfall missing | 59 | 5.1% | 52.5 / 37.3 / 10.2 | 50.8 / 42.4 / 6.8 |
| < 3 earlier records | 276 | 26.4% | 19.2 / 36.2 / 44.6 | **0.0 / 80.4 / 19.6** |
| 3+ earlier records | 1,477 | 10.4% | 73.6 / 20.2 / 6.2 | 81.9 / 11.0 / 7.2 |
| No local history (simulated new region) | 1,753 | 52.2% | 0 / 0 / **100** | 0 / **100** / 0 |
| State unseen by model, history kept | 1,065 | 14.0% | 0 / 84.8 / 15.2 | 0 / 87.2 / 12.8 |

**How missing evidence is handled**
* **Missing data are never treated as typical.**
  * Rainfall stays missing and is listed in the case's missing evidence.
  * History is computed only from earlier official yields.
  * A crop-average placeholder used when there is no history is labelled "not evidence".
* **Part A vetoes still FLAG** cases without history (unit errors above the crop ceiling, impossible soil tests).

## 4. Final untouched test 2018–2022 (frozen system, run once)

### Verification of model predictions

1,020 records, 75 unreliable (7.4%).

| | **v2.2 (frozen)** | v2.1 (frozen, own predictor) |
|---|---:|---:|
| Accept / review / flag % | 86.3 / 12.7 / 1.1 | 72.2 / 24.4 / 3.4 |
| False rejection | 0.51% | 1.53% |
| False acceptance | **70.7%** | 40.0% |
| Unreliable among accepted | 6.0% | 4.4% |
| FLAG precision / recall / F1 | 45.5 / **6.7** / 11.6 | 34.3 / 15.0 / 20.9 |
| Non-acceptance recall (FLAG or REVIEW) | **29.3%** | 60.0% |
| Accepted MAPE (all) | 9.9% (11.3%) | 8.7% (11.6%) |
| AUROC / AUPRC | 74.1 / 22.5 | 76.9 / 26.7 |

The v2.1 engine judges v2.1's own predictions, so its labels differ slightly from v2.2's.

| v2.2 AUROC minus (same records) | Difference | 95% CI |
|---|---:|---|
| Historical only (67.9) | +6.1 | 1.1 to 11.7 |
| Conformal only (69.7) | +4.4 | −0.9 to 10.2 |

### Claims

| | **v2.2: accept / review / flag** | v2.1: accept / review / flag |
|---|---|---|
| Genuine official yields (1,020) | 70.1 / 27.3 / **2.7** | 69.0 / 26.9 / 4.1 |
| Injected entry errors | **0.22** / 11.5 / **88.3** | 1.42 / 37.8 / 60.8 |
| No local history (simulated) | 0 / **100** / 0 | — |

Entry errors accepted by type (v2.2): wrong crop 1.0%, digit transposition 0.8%, every other type 0%.

### Why the final test went wrong for model predictions

From the saved outputs, without changes:

* **Rainfall missing everywhere.** Every 2018–2022 case lacks rainfall (`rain_missing` = 1). Only 59 development cases did, and those had few errors (5.1% unreliable). The risk model's negative coefficient for missing rainfall was learned from those 59 cases, so it lowered every 2018–22 risk.
* **Fixed accept threshold.** τ_accept stayed at the development base rate of 13.4%, while the 2018–22 base rate is 7.4%.
* **Result:** 880 of 1,020 cases fell below τ_accept. Acceptance barely enriches reliability (6.0% unreliable among accepted vs 7.4% overall).
* **No correction after reading the results.** Under the protocol, the frozen engine stays as tested.

## 5. Conclusions

| Goal | Status | Evidence |
|---|---|---|
| Risk probability interpretation corrected (Task 4) | **PASS** | Calibrated in development (mean 12.5% vs 12.9%); terminology updated. Under-predicted under the 2018–22 shift. |
| Better ranking than conformal-only | **PARTIAL** | Development +10.7 (significant); final +4.4 (not significant) |
| Better than v2.1 on claims | **PASS** | Final: entry errors accepted 1.42% → 0.22%; genuine yields flagged 4.1% → 2.7% |
| Better FLAG recall at matched FR (Task 5) | **FAIL** | Development 40.3% → 22.1%; final 15.0% → 6.7% |
| Useful acceptance on model predictions | **FAIL on final test** | False acceptance 70.7% vs 40.0% (v2.1) |
| Abstain instead of unjustified FLAG (Task 7) | **PASS** | No-history cases 100% REVIEW; Part A vetoes kept |

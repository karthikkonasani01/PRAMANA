# Verification model comparison (v2.3, development data)

## Sources and protocol

**Sources**
* `scripts/31_v23_verifier_candidates.py`, `32_v23_rain_stress.py`, `33_v23_select.py`
* Tables: `reports/tables/v23/cand_*.csv`, `s1_*.csv`, `selection*.json`
* Case-level results: `reports/tables/v23/cand_cases.csv.gz`, `s1_cases.csv.gz`

**Inputs.** Every candidate scores the **identical saved M6-H predictions**: rolling-origin out-of-fold cases 2004–2017. The predictor is not refitted, and 2018–2022 is not read.

**Labels:** reliable APE ≤ 15%, borderline 15–30%, unreliable > 30%. Risk models are trained on all three categories (target: unreliable vs not).

**Forward chaining over evaluation years 2008–2017 (1,753 predictions, 226 unreliable)**
* For year Y, the risk model is fitted on years < Y.
* The Platt calibrator and thresholds are fitted on an inner out-of-fold set: years max(2006, Y−4) … Y−1, each predicted by a model fitted on earlier years.

**Common decision policy (V1–V6)**
* τ_flag = 95th percentile of calibrated risk of reliable inner cases with history (false rejection ≤ 5%).
* τ_accept = the largest value with inner false acceptance ≤ 40%.
* ACCEPT also needs sufficient evidence, a calibrated interval and no Historical warning.
* Part A vetoes FLAG.

**V0** keeps the v2.2 rules: base-rate τ_accept and in-sample τ_flag.

**Evidence-removal conditions.** Evidence is removed, never invented:

| Condition | What is removed |
|---|---|
| C1 | Nothing (as recorded) |
| C2 | Rainfall, from the whole fold |
| C3 | Local history (agents re-run) |
| C4 | Local history and rainfall |
| C5 | Soil |
| S1 | Stress test, see below |

* **S1 stress test.** Years 2008–2016 are held out. Training uses all other development years, including the 2017 rainfall-missing subset, like the frozen v2.2 model. The held-out year is scored as recorded (S1a) and with rainfall removed (S1b).
* Augmented copies (V4) stay in their record's year, so in the same fold.

## Candidates

| | Description | Features |
|---|---|---|
| V0 | v2.2 engine | Three-class logistic incl. rainfall |
| V1 | Historical only | 1 − Historical score |
| V2 | Conformal only | Interval width |
| V3 | Weather-independent regularised logistic, C = 0.1, binary | Volatility, n_prev, history missing flags, deviation from last year / 3-year mean / Historical expectation, interval width, OOD, interval-calibrated flag, \|z\|, Historical score and confidence, Historical and Crop-requirement warnings, crop |
| V4 | Missingness-aware logistic | V3 features + rainfall, trained on each record twice (with and without rainfall) |
| V5 | Gradient boosting (HistGradientBoosting, depth 3, 200 iterations) | V3 features |
| V6 | Availability-aware hybrid: V3–V5 + abstention for evidence patterns with < 100 calibration cases or < 10 unreliable | as base |

**No feature uses the actual yield** (test `test_features_never_use_the_actual_yield`).

## 1. Development results (C1, forward-chained 2008–2017)

| | AUROC | AUPRC | Brier | ECE | Accept % | Review % | Flag % | False rej. | False acc. | Non-acc. recall | FLAG prec. / recall / F1 | Unrel. among acc. | MAPE acc. | AURC | Fit time, 10 folds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| V0 v2.2 | 78.59 | 39.85 | 0.0948 | 0.023 | 69.0 | 21.9 | 9.1 | 5.03% | 36.3% | 63.7% | 31.3 / 22.1 / 25.9 | 6.8% | 11.2% | 4.90 | 0.8 s |
| V1 Historical | 73.14 | 28.82 | 0.1029 | 0.016 | 68.6 | 22.1 | 9.3 | 7.09% | 37.6% | 62.4% | 26.4 / 19.0 / 22.1 | 7.1% | 11.8% | 6.40 | 0.6 s |
| V2 Conformal | 67.11 | 22.63 | 0.1087 | 0.017 | 71.3 | 19.8 | 9.0 | 4.78% | 40.3% | 59.7% | 30.6 / 21.2 / 25.1 | 7.3% | 12.1% | 7.92 | 0.5 s |
| **V3 weather-indep. LR** | 78.35 | **40.50** | **0.0947** | 0.019 | 69.2 | 21.3 | 9.5 | 5.36% | 36.7% | 63.3% | 32.9 / **24.3** / **28.0** | 6.8% | 11.5% | 4.97 | 2.0 s |
| V4 missingness-aware | 77.56 | 39.62 | 0.0950 | 0.017 | 68.6 | 21.8 | 9.6 | 5.28% | 36.7% | 63.3% | 33.3 / 24.8 / 28.4 | 6.9% | 11.7% | 5.26 | 2.4 s |
| V5 gradient boosting | 77.58 | 36.09 | 0.0975 | 0.017 | 67.7 | 23.2 | 9.1 | 5.03% | 36.7% | 63.3% | 33.3 / 23.5 / 27.5 | 7.0% | 11.3% | 5.04 | 7.1 s |
| V3 + V6 | 78.35 | 40.50 | 0.0947 | 0.019 | 65.6 | 29.3 | 5.1 | 1.98% | 34.5% | 65.5% | 34.8 / 13.7 / 19.7 | 6.8% | 11.1% | 4.97 | 2.0 s |

**Paired cluster bootstrap (state-year), C1, minus V0**

| | AUROC | False acceptance |
|---|---|---|
| V3 | −0.19 (CI −1.59 to 1.23) | +0.46 (CI −2.17 to 3.15) |
| V4 | −1.02 (CI −2.23 to 0.13) | — |
| V5 | −0.96 (CI −3.34 to 1.39) | — |

**With rainfall observed, no candidate ranks or decides better than v2.2.** V3 is statistically equivalent to it.

## 2. Evidence-removal results

| Condition | V0 v2.2: false acc. / accept % | V3: false acc. / accept % |
|---|---|---|
| C2 rainfall removed (forward-chained) | 35.8% / 68.7 | 36.7% / 69.2 (identical to C1) |
| C3 local history removed | 0% / 0 (100% REVIEW) | 0% / 0 (100% REVIEW) |
| C4 history + rainfall removed | 100% REVIEW | 100% REVIEW |
| C5 soil removed | identical to C1 | identical to C1 (soil is not a risk input) |
| **S1a as recorded** | 33.0% / 67.3 | 43.5% / 74.4 |
| **S1b rainfall removed** | **55.5% / 81.4** (FLAG recall 8.1%, FR 0.1%) | **43.5% / 74.4** (unchanged; FR 4.7%) |

**S1b label × decision counts** (held-out years 2008–2016):

| | Reliable: ACCEPT / REVIEW / FLAG | Unreliable: ACCEPT / REVIEW / FLAG |
|---|---|---|
| V0 | 934 / 129 / 1 | **116** / 76 / 17 |
| V3 | 891 / 123 / 50 | **91** / 70 / 48 |

### Why C2 failed as a test

C2 cannot reproduce the failure. Forward-chained models (years < 2017) never see a rainfall-missing training case, so the coefficient is 0. This was found after running and recorded as an amendment (`selection_amended.json`).

**S1 does reproduce the failure.** Its training contains later years, so it is a robustness stress test, not a temporal performance estimate.

**S1a shows the cost of V3's policy.** With rainfall present and in-sample thresholds, V3 accepts more than V0 (FA 43.5% vs 33.0%). Its 40% false-acceptance target is set on training cases, and in this non-temporal setting it lands above target.

## 3. Selection

**The rule was fixed in script 31 before running.** The C2 reference was replaced by S1b, as recorded in the amendment. Results by candidate:

| Candidate | Qualifies? | Reason |
|---|---|---|
| **V3** | **Yes** | All seven checks; S1b false acceptance 12.0 points below V0 |
| V4 | Yes | 10.5 points below V0, but not preferred: no CI-supported AUROC gain (−1.02 vs V0) and S1b FA 1.4 points *higher* than V3 |
| V5 | **No** | S1b FR 5.64% > 5.5%; FA only 7.2 points below V0 |
| V6 | Not adopted | Costs 3.6 points of coverage in C1 (limit 2) for a 2.2-point FA gain. Unsupported patterns are only **labelled** "risk score", not abstained on. |

**Selected: V3.** It is the simplest candidate that removes the failure mechanism by construction (no weather input) with no measurable loss on observed-rainfall data.

## 4. What the improvement is, and what it is not

**Is:** robustness. Missing or systematically absent rainfall can no longer lower the risk. Calibration and thresholds are set on out-of-fold data with a risk-coverage policy.

**Is not:** better ranking. Development AUROC ≈ 78.4 for V3 against 78.6 for V0. **No candidate reached 80%**, and gradient boosting did not help.

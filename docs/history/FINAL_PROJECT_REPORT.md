# PRAMANA — Final project report (v2.1, December 2026)

**PRAMANA: A Multi-Agent Agronomic Verification Framework for Reliable Crop-Yield Prediction**

* Team: Ayesha Farheen, Konasani Karthik, Kumbha Sirisha. Guide: Mr. Vinay Kumar.
* Base paper: Hoque et al., *IEEE Access* 12, 47768–47786, 2024, doi:10.1109/ACCESS.2024.3383309.

This report summarises the completed project. **All numbers are copied from generated files.** Each section names its source:
* `PAPER_READY_RESULTS.md`, `reports/KEY_NUMBERS.json`
* `reports/*_REPORT.md`
* `reports/tables/`

## 1. Problem

* A crop-yield model always produces a number, even when the inputs are unusual, incomplete or inconsistent.
* A yield figure entered by a person can be wrong by a unit (quintal vs tonne, acre vs hectare).
* The base paper reports R² 99.98%, but on a random split where every test row has a same-crop, same-year, same-yield twin in training.

**PRAMANA's aim** is to tell, for one crop, state, season and year, whether a candidate yield can be trusted: **ACCEPT**, **REVIEW** or **FLAG**, with the evidence behind the decision.

## 2. What was built

| Part | Implementation |
|---|---|
| Data | DES district APY → state × crop × season × year (2,996 records, 1997–2014, 32 states, 8 crops); IMD rainfall; NASA POWER weather; SoilGrids soil; FAO ECOCROP. Untouched 2015–2017 test from the India Data Portal (DES) and IMD to 2017. Manifest, data dictionary, provenance and authenticity reports. |
| Base-paper reproduction | Row counts and R² reproduced; MAE not reproduced (investigated, cause unknown); twin leakage characterised |
| Predictors | M0–M6 compared. Deployed predictor **M6** = 3-year mean × a shrunken ridge correction from weather anomalies, soil and history dynamics. Conformal 80% interval; out-of-distribution score. |
| Agents | Yield Prediction, Historical Evidence, Crop Requirement, Weather, Soil. Deterministic, evidence-producing, no LLM at run time. |
| Engine (v2.1) | **Part A**: critical agronomic findings → FLAG. **Part B**: a logistic risk model (estimated probability of a > 30% error) calibrated on rolling-origin cases 2004–2011. ACCEPT needs low risk, sufficient evidence and no Historical warning; otherwise REVIEW. The v1 ACS is still shown as a consistency score. |
| Software | FastAPI service; 3D web app and classic dashboard on the live engine; 120 automated tests; a browser end-to-end test of all three decisions; `run_all.py` rebuilds everything |

## 3. Evaluation design

| Design | Details |
|---|---|
| Fixed benchmark | train 1997–2009, calibrate 2010–11, test 2012–14. Previously seen in v1, so **nothing in v2 was tuned on it**. |
| Rolling origin | target years 2004–2011: model selection, verifier fitting, thresholds |
| Frozen independent benchmark | 10 categories, built and hashed before the v2 verifiers were fitted, without the engine's own thresholds |
| Untouched test | 2015–2017, 563 records never used for any decision |
| Leave-one-state-out | with and without local history |
| Missing evidence, graded noise, ablation, sensitivity | as in `reports/ROBUSTNESS_AND_ABLATION_REPORT.md` |

## 4. Main results

### 4.1 Prediction (`reports/MODEL_COMPARISON_REPORT.md`)

Untouched 2015–2017, mean |log error| (MAPE):

| Model | Error |
|---|---|
| **M6** | **0.166 (18.2%)** |
| Last year's yield (M1) | 0.173 (18.4%) |
| 3-year mean (M2) | 0.172 (18.6%) |
| v1 enhanced model (M5) | 0.179 (18.9%) |

* M6 is significantly better than M2 and M5, but not distinguishable from M1.
* On the 2012–14 benchmark, persistence was best (0.136) and M6 (0.145) matched M2 (0.147).
* **Conclusion: machine learning adds only a small improvement over carrying the official history forward.** Weather explains a small part of the year-to-year deviations, and static soil none.

### 4.2 Verification (`reports/INDEPENDENT_VALIDATION_REPORT.md`, untouched 2015–2017)

| | v1 engine | **v2.1** | Conformal-only check |
|---|---|---|---|
| AUROC, real prediction errors | 69.5% | **83.9%** | 85.0% |
| Good predictions flagged | 11.2% | **4.1%** | 3.8% |
| Unreliable among accepted | 12.0% | **8.0%** | 6.8% |
| Accept / review / flag (%) | 82.6 / 0.2 / 17.2 | **64.3 / 25.2 / 10.5** | 68.4 / 21.0 / 10.7 |
| Unit and entry errors accepted | 4.1% | **1.2%** | 34.3% (2012–14 benchmark) |
| Genuine official yields flagged | 25.4% | **11.2%** | — |

* MAPE of accepted predictions: 11.5% (all predictions: 18.2%).
* **Significantly better than v1:** +14.3 AUROC points (95% CI 8.3 to 20.5).
* **Not significantly different from the conformal-only check on real errors** (−1.1, CI −4.0 to 1.9).
* **v2.1's advantage over simple checks is on claimed yields:** it catches entry errors and rarely flags genuine figures.

### 4.3 What did not work

* **The multi-agent learned fusion did not beat a single logistic model** on the same raw evidence: AUROC 2.5 points lower out-of-fold, CI 0.1 to 5.0.
* **Crop Requirement, Weather and Soil agents:** their scores carry no signal about real prediction errors. They are kept for contradiction checks and explanations.
* **Heat thresholds:** compared with a monthly-maximum temperature, so they penalise wheat and potato in normal seasons. Documented, not fixed.
* **The 80% interval under-covers** (70.2% on untouched data).
* **New states with no yield history** cannot be predicted or verified usefully.
* **The v2.0 engine accepted 11% of injected entry errors.** The v2.1 claim gate fixes this. It was designed on 2004–2011 data after the benchmark revealed the problem, and was confirmed on the untouched years.

## 5. Bugs found and fixed during validation

| # | Bug | Fix |
|---|---|---|
| 1 | v1 threshold calibration pooled synthetic contradictions, collapsing the REVIEW band (τ_accept = τ_flag = 0.7905) | Calibration on real OOF cases; base-rate ACCEPT rule |
| 2 | The ECOCROP temperature veto fired on genuine records whose APY season label does not match the weather window (Odisha "Summer" wheat) | Demoted to a WARNING for crops with an established local record |
| 3 | A partial IMD annual total (Coastal Karnataka, January 2012 missing) produced a false "impossible weather" veto | `rain_annual_partial` flag |
| 4 | The out-of-distribution score crashed on missing weather inputs | Missing inputs scored as typical |
| 5 | The determinism test required bit-identical results across operating systems | Documented 1e-9 relative tolerance |

## 6. Data provenance (`reports/DATASET_AUTHENTICITY_REPORT.md`)

* **Byte-identical to independent public copies:** Kaggle, DES APY, IMD and ECOCROP.
* **The 2015–2017 extract** matches the project data on the overlap (99.2% of state yields within 1%).
* **NASA POWER is UNVERIFIED.** It was not re-fetched (the API is unreachable from the build environment), but its rainfall agrees with independent IMD gauge data.
* **SoilGrids is UNVERIFIED and flagged.** ISRIC says its REST API was paused, which conflicts with the recorded download date. The results do not depend on soil.
* **Soil N/P/K and measured moisture** are not available for the study period. They are not imputed, and user soil tests are supported.

## 7. Verdict

**RESEARCH VALIDATED.** The implementation and scientific evaluation are complete, including negative results.

* **Not yet PAPER READY.** The manuscript is still to be written (all material is in `PAPER_READY_RESULTS.md`).
* **Two open provenance items:** NASA POWER and SoilGrids should be re-fetched with `scripts/verify_refetch.py`.
* **Windows confirmation pending:** run `pytest` and the browser test on the team's PC.

See `docs/history/PROJECT_COMPLETION_REPORT.md`.

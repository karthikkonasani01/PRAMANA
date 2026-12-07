# PAPER_READY_RESULTS_V23: consolidated research evidence (final research release)

**What this document is**
* It replaces the v2.1 file, which is kept as `reports/PAPER_READY_RESULTS_v21_superseded.md`. It is **not** the manuscript.
* Every number was produced by a script in this repository and re-computed by `scripts/37_release_audit.py`.

## 1. Research objectives

1. Reproduce the IEEE Access 2024 base paper and test its evaluation.
2. Build a temporally honest crop-yield predictor for Indian state-level official yields.
3. Build an **agronomic verification framework** that returns ACCEPT / REVIEW / FLAG for:
   * a model's yield prediction (*is it likely more than 30% wrong?*);
   * a submitted yield value (*is it a data-entry error?*).

   It must use only evidence available before the outcome, abstain when evidence is missing, and report a calibrated risk where one can be justified.

## 2. Base paper and its limitations

**Paper.** Hoque et al., "Incorporating Meteorological Data and Pesticide Information to Forecast Crop Yields Using Machine Learning", *IEEE Access* 12, 47768–47786, 2024, doi:10.1109/ACCESS.2024.3383309 (`hoque2024incorporating`).

**Reproduced** (`reports/BASE_PAPER_REPRODUCTION_FINAL.md`)
* Data-cleaning row counts: 28,242 → 4,048 → 3,384 → 3,142.
* The tuned GBR's R²: 99.99% on a random 80/20 split.

**Limitations found**
* **Random-split leakage.** Every test row has a same-crop, same-year, same-yield "group twin" in training. Under a temporal split (test 2009–13), GBR R² falls to 94.75% and MAPE rises to 16.6%. That is no better than a crop-mean model without weather (R² 94.01%, MAPE 15.6%).
* **The published MAE (0.0182 t/ha) is not reproduced.** Ours is 3.4× higher, and no single rescaling explains the gap.
* **Country-level data:** no state, season or history evidence.

PRAMANA extends the base paper: same problem (yield forecasting with weather), the base paper's algorithm and inputs reproduced as a baseline, then a temporally valid predictor and the verification framework.

## 3. Data actually used by the final primary system

Details: `FINAL_DATASET_MANIFEST.csv`.

| Data | Use | Period |
|---|---|---|
| DES district APY (data.gov.in), aggregated to state | Labels, history, Historical agent | 1997–2014 |
| India Data Portal APY extract (DES) | Labels and history 2015–2017 (development); **2018–2022 benchmark** | 1997–2022 |
| IMD sub-division monthly rainfall (1901–2015 and 1901–2017 releases) | Weather agent evidence only; **missing for every season from 2018** | to 2017 |
| FAO ECOCROP (OpenCLIM copy) | Crop Requirement ranges | static |

**Excluded or limited**
* **Excluded:** NASA POWER and SoilGrids (provenance unverified); the Kaggle base-paper file (reproduction only).
* **Soil evidence:** user-supplied soil tests only.
* **Granularity:** predictions are **state × crop × season × year**, not field-level.

**Counts**

| Set | Records |
|---|---:|
| Development panel, 1997–2017 | 3,618 |
| Predictor training, 1997–2015 | 3,201 |
| Rolling-origin out-of-fold verification cases, 2004–2017 | 2,485 |
| Benchmark, 2018–2022 | 1,020 |

## 4. Methods (full specification: `docs/final/FINAL_MODEL_SPECIFICATION.md`)

| Component | Formulation |
|---|---|
| Predictor M6-H | log ŷ = 3-year mean log yield + ridge(α = 1000) on 7 history-dynamics features + crop/season one-hot; trained 1997–2015 |
| Interval | Normalised split conformal: ŷ·exp(±qσᵢ), σᵢ = max(sd of last ≤ 5 log yields, 0.05), q = 1.7786 from 914 forecast errors 2013–2017 (Lei et al. 2018) |
| Agents | Historical Evidence, Crop Requirement (ECOCROP; heat advisory), Weather (IMD rainfall), Soil (user tests). CRITICAL findings = Part A vetoes. |
| Risk model (predictions) | Binary logistic, C = 0.1, 15 weather-independent features + crop. Target APE > 30%; 2,485 training cases. Platt scaling (Platt 1999) a = 0.667, b = −0.445 from 761 out-of-fold cases. |
| Decision | Veto → FLAG. Predictions: risk ≥ 0.269 with history → FLAG; risk ≤ 0.192, sufficient evidence and no Historical warning → ACCEPT; else REVIEW (abstain without history). Submitted values: v2.2 interval-position rule (z_flag 2.381). |

**Temporal protocols**
* **Development:** rolling origin, train ≤ Y−3; nested hyper-parameter choice on Y−2..Y−1.
* **Verifier:** forward chaining over evaluation years 2008–2017 (inner out-of-fold calibration). Plus a leave-one-year-out stress test.
* **Frozen evaluations:**

| Version | Freeze | Evaluated on |
|---|---|---|
| v2.2 | `FREEZE_v22.json` | 2018–2022, once: untouched at that time |
| v2.3 | `FREEZE_v23.json`, two attempts (§10) | 2018–2022, **previously inspected** |

## 5. Prediction results

**2018–2022, 1,020 records.** The M6-H predictor was frozen before that period was read (v2.2 freeze), so **for the predictor this was an untouched test.**

| Model | R² | MAPE | MAE t/ha | RMSE t/ha | Mean \|log error\| |
|---|---:|---:|---:|---:|---:|
| **M6-H** | **96.5866%** | **11.2778%** | **0.508781** | **1.188399** | **0.1077** |
| v2.1 predictor (M6, frozen) | 96.38% | 11.55% | 0.532 | 1.223 | 0.1125 |
| 3-year mean | 96.11% | 11.70% | 0.544 | 1.269 | 0.1156 |
| Last year's yield | 95.87% | 11.88% | 0.536 | 1.308 | 0.1170 |

**Paired state-year bootstrap of mean |log error|** (M6-H minus comparator; all significant):

| Comparator | Difference | 95% CI |
|---|---:|---|
| Last year's yield | −0.0093 | −0.0173 to −0.0020 |
| 3-year mean | −0.0079 | −0.0119 to −0.0043 |
| v2.1 predictor | −0.0048 | −0.0068 to −0.0029 |

**80% interval coverage:** 86.1% (v2.1 interval: 73.9%).

**Development (2004–2017)**
* M6-H 0.1529 vs persistence 0.1599 (difference −0.0069, CI −0.0136 to −0.0005).
* Feature groups: history dynamics −0.0059 (CI −0.0083 to −0.0034). Rainfall, agronomic rain terms, NASA and soil: no measurable gain (CIs include 0).

## 6. Verification results: model predictions

**2018–2022 is a previously inspected regression benchmark,** not an independent test of v2.3. It holds 1,020 predictions, 75 unreliable (7.35%).

| | v2.2 (frozen) | **v2.3** | Paired difference, 95% CI |
|---|---:|---:|---|
| AUROC | 74.12% | **73.4617%** | −0.68 (−2.23 to 0.68) |
| AUPRC | 22.46% | **24.0276%** | |
| False acceptance | 70.67% | **52.00%** | **−18.6 (−28.3 to −9.3)** |
| Non-acceptance recall (FLAG or REVIEW) | 29.33% | **48.00%** | +18.6 (+9.3 to +28.3) |
| FLAG recall / precision | 6.67% / 45.5% | **10.6667%** / 20.5% | |
| False rejection | 0.51% | **2.5349%** | +2.0 (+1.2 to +3.0) |
| Acceptance coverage | 86.27% | **79.7059%** | −6.5 (−8.3 to −4.9) |
| Unreliable among accepted | 6.02% | **4.797%** | |
| Accepted MAPE (all 11.28%) | 9.86% | **8.9895%** | |
| Brier / ECE (mean risk; observed 7.35%) | 0.0655 / 0.042 (3.2%) | 0.0652 / 0.046 (12.0%) | |

**Development, forward-chained 2008–2017** (1,753 predictions, 226 unreliable): v2.3 (V3) AUROC 78.35, false acceptance 36.7%, FR 5.36%, coverage 69.2%. v2.2 (V0) gives 78.59 / 36.3% / 5.03% / 69.0%; the AUROC difference is −0.19 (CI −1.59 to 1.23).

**Baselines and candidates (development / 2018–22 AUROC)**

| Verifier | Development | 2018–22 |
|---|---:|---:|
| Historical only | 73.1 | 67.9 |
| Conformal width only | 67.1 | 69.6 |
| Rules only | 56.2 | — |
| Missingness-aware LR | 77.6 | 73.3 |
| Gradient boosting | 77.6 | 72.0 |

## 7. Verification results: submitted values

**2018–2022.** v2.3 decisions are identical to v2.2 for all 1,934 cases.

| Submitted values | n | ACCEPT | REVIEW | FLAG |
|---|---:|---:|---:|---:|
| Injected entry errors | 914 | **0.2188%** | 11.49% | **88.2932%** |
| Genuine official yields | 1,020 | 70.10% | 27.25% | **2.6471%** |
| No local history (simulated new region) | 1,020 | 0 | 100% | 0 |

## 8. Missing-evidence experiments, ablation and sensitivity

| Experiment | Finding |
|---|---|
| Rainfall removed from 2,426 development cases (v2.2 risk model) | Every risk lowered (mean 13.6% → 4.7%); unreliable cases accepted 30% → 67%; AUROC unchanged. This is the root cause of the v2.2 failure. |
| Stress test S1: held-out years, rainfall removed, training includes the rainfall-missing subset | v2.2 false acceptance 33.0% → 55.5%. v2.3 unchanged at 43.5% (no weather input). |
| History removed (agents re-run) | All verifiers abstain (100% REVIEW); AUROC 48–55 (no information) |
| Soil removed | No effect (soil is not a risk input) |
| Agent ablation (v2.1) | Soil, Weather and reconciliation have no measurable effect on ranking; the Historical agent is the strongest single verifier |
| Rule-constant sensitivity (2014–17) | Decisions on predictions unchanged across envelope 2.0–3.0×, \|z\| 3–5, σ floor 0.04–0.10, ceiling ×0.9–1.1; the claim gate is redundant |
| Unsupported evidence patterns, 2018–22 | 103 of 1,020 cases; 23 accepted, 2 of them unreliable. Abstaining on them (V6) was rejected on development (coverage −3.6 points for a −2.2 point FA gain) and **not re-chosen after the benchmark** |

## 9. Negative results

1. **Verification ranking did not improve after v2.1.** AUROC was about 78–79 in development and 73–74 on 2018–22 for every candidate, and no candidate reached 80.
2. **Gradient boosting and missingness augmentation** did not beat a regularised logistic model.
3. **Weather and soil add no predictive value** at state level once yield history is used.
4. **A conformal-width-only check is not significantly worse** than v2.3 on 2018–22 ranking (AUROC difference +3.8, CI −1.8 to 10.1).
5. **v2.3 FLAG recall (10.7%) is low.** Most unreliable predictions are sudden single-season shocks that the available evidence cannot foresee.
6. **Risk calibration does not transfer across error regimes.** v2.2 under-predicted and v2.3 over-predicts on 2018–22.
7. **The base paper's headline accuracy reflects random-split leakage.**

## 10. Protocol disclosures

* **2018–2022 was inspected before v2.3 was designed.** v2.3's numbers there are retrospective.
* **v2.3 selection rule amended once,** because the original rainfall-removal test could not reproduce the failure.
* **The first v2.3 freeze implemented the rejected V6 option.** It was corrected to the selected V3 (which made results slightly worse), frozen again, and **both records are preserved**.
* **Release fixes changed no decisions:** claim-risk terminology, and submitted value = prediction.

## 11. Supported and unsupported claims

**Supported:** `docs/final/FINAL_SUPPORTED_RESEARCH_CLAIMS.md`.

**Not supported**
* Model-agnostic superiority.
* External or independent validation of v2.3.
* AUROC ≥ 80%.
* Field-level use.
* Calibrated probabilities for submitted values.
* Any benefit from weather or soil.

## 12. Limitations and future scope

See `docs/final/FINAL_LIMITATIONS_AND_FUTURE_WORK.md`.

## 13. Verified references

All in `reports/VERIFIED_REFERENCES.bib` (27 entries). Key methods references:

| Key | Reference |
|---|---|
| `hoque2024incorporating` | Base paper |
| `lei2018distribution` | Split and normalised conformal; JASA 113(523):1094–1111 |
| `romano2019cqr` | Conformalised quantile regression, used by v2.1 |
| `gibbs2021adaptive` | Adaptive conformal inference, NeurIPS 2021 (evaluated, not selected) |
| `platt1999probabilistic` | Platt scaling |
| `geifman2017selective` | Risk-coverage evaluation |

Agronomic thresholds: `reports/AGRONOMIC_THRESHOLD_REGISTER_v22.csv`.

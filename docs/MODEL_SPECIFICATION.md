# Final model specification: PRAMANA v2.3 research release

**Sources of every value:** `models/pramana_v23.joblib` (+ `.env.json`), `models/engine_v23.yaml`, `models/engine_v22.yaml`, `FREEZE_v23.json`.

**Release tag:** `v2.3-release`.

## 0. Unit of analysis

* **One record** = one Indian **state** × crop × season × crop year (Kharif / Rabi / Summer / Whole Year windows).
* **Crops (8):** Rice, Wheat, Maize, Potato, Sweet potato, Sorghum (Jowar), Soybean, Cassava (Tapioca).
* **Yield** = production / area (t/ha) from official DES APY district records, aggregated to state.
* **Not field-level and not district-level.**

## 1. Prediction model: M6-H (unchanged since v2.2)

**Point prediction**

$$\log \hat{y}_i = m_i + f(\mathbf{h}_i), \qquad m_i = \text{mean of the last}\le 3\text{ official log yields within 5 years}$$

$f$ is a ridge regression (scikit-learn `Ridge`, α = 1000, shrink = 1) on standardised history dynamics plus one-hot crop and season.

**History-dynamics inputs (7)**

| Input | Definition |
|---|---|
| momentum | lag1_log − m |
| district_gap | district-based expectation − m |
| sd_log | SD of the last ≤ 5 earlier log yields; crop median if missing |
| n_prev | number of earlier records |
| missing flags (3) | lag1, mean3 and district inputs missing |

**Model size and data**
* 21 coefficients; intercept 0.0161.
* Largest coefficients: momentum +0.0237, district_gap +0.0198, sd_log +0.0174 (per SD).
* **No weather or soil input.**
* **Training:** 3,201 state records, crop years 1997–2015.

**Selection.** Nested rolling-origin validation (targets 2004–2017) chose α = 1000 and shrink = 1 (the modal fold choice). Rainfall, agronomic rain terms, NASA POWER and SoilGrids gave no measurable gain (`docs/history/v2.2/FINAL_MODEL_BENCHMARKS.md`).

## 2. Prediction interval: normalised split conformal (N5)

$$[\hat y_i e^{-q\sigma_i},\ \hat y_i e^{+q\sigma_i}], \qquad \sigma_i=\max(\text{sd\_log}_i, 0.05), \qquad q = Q_{\lceil (n+1)0.8\rceil/n}\{|\log(y_j/\hat y_j)|/\sigma_j\}$$

**Calibration of q**
* Computed over n = 914 genuine forecast errors of 2013–2017. Each year t was predicted by a model trained on years ≤ t − 3. Result: **q = 1.7786**.
* Method: locally weighted (normalised) split conformal (Lei et al. 2018, Sec. 5.2).

**"Not calibrated" cases.** Records with fewer than 3 earlier records are marked "interval not calibrated" and can never be ACCEPTED.

## 3. Agronomic agents

The same agents as v2.2 (`docs/history/v2.2/FINAL_AGENT_VALIDATION.md`).

| Agent | Evidence |
|---|---|
| Historical Evidence | Official yield history, district expectation, trend z-score, envelope (2.5× / 0.25×) |
| Crop Requirement | FAO ECOCROP ranges, crop yield ceiling. Heat checks are advisory only; NASA temperature is excluded, so they are inactive. |
| Weather | IMD season rainfall vs normal; missing from 2018 |
| Soil | User-supplied soil tests only |

**Part A vetoes (CRITICAL findings → FLAG)**
* Yield above the crop ceiling.
* Yield outside the record's own history envelope (≥ 5 records).
* Physically impossible inputs.

## 4. Model-prediction verifier: v2.3 risk model

**Formulation.** Binary logistic regression (C = 0.1, L2), followed by Platt scaling (Platt 1999):

$$r_i = \sigma\big(a\cdot \operatorname{logit}(\tilde p_i) + b\big),\quad \tilde p_i = \sigma(\beta_0 + \boldsymbol\beta^\top \mathbf{z}_i),\quad a = 0.6673,\ b = -0.4452$$

**Target:** APE > 30%, on all cases (reliable, borderline and unreliable).

**Training and calibration data**
* Training: **2,485** rolling-origin out-of-fold development cases (target years 2004–2017).
* Platt calibration: **761** forward-chained out-of-fold cases of 2014–2017, 117 unreliable.

**Inputs z (15, standardised, + crop one-hot; no weather, no actual yield)**

| Input | β (per SD) | | Input | β (per SD) |
|---|---:|---|---|---:|
| previous-year yield missing | +0.503 | | district history missing | +0.281 |
| OOD score | +0.323 | | dev. from last year | +0.289 |
| log interval width | +0.225 | | Historical score | −0.264 |
| Historical warning | −0.185 | | dev. from 3-yr mean | +0.149 |
| interval calibrated | +0.142 | | dev. from Historical expectation | +0.128 |
| Historical confidence | +0.122 | | \|trend z\| | −0.085 |
| sd_log | −0.077 | | n_prev | −0.038 |
| Crop-requirement warning | +0.016 | | intercept | −2.241 |

**Correlated inputs.** Some signs are not interpretable one by one, because several inputs are strongly correlated: sd_log with interval width (r = 0.94), n_prev with the interval-calibrated flag (0.90), Historical score with the warning flag. The model is used for its calibrated total risk, not for its individual coefficients.

**Meaning of the risk**
* **For model predictions:** an estimated, calibrated, *unconditional* probability that the prediction is more than 30% from the official yield. It is labelled a calibrated probability only for the supported evidence pattern (≥ 3 earlier records, last-year and district history present: 917 of 1,020 benchmark cases). Other patterns are labelled **"risk score"**.
* **For submitted values:** a **plausibility score**, never a calibrated probability (release fix, §6).

## 5. Decision algorithm

```
1  if any agent reports a CRITICAL finding (Part A veto)                   -> FLAG
2  if the candidate is a SUBMITTED value (user supplied, or != prediction):  v2.2 claim rule (unchanged)
       z = |log(candidate / prediction)| / log(upper / prediction)
       z > z_flag = 2.381 (95th pct of genuine official yields, 2004-2017) -> FLAG
       z <= 1, no Historical warning, sufficient evidence,
               claim plausibility <= 0.134 (v2.2 tau_accept)                -> ACCEPT
       otherwise                                                            -> REVIEW
3  the candidate is the MODEL PREDICTION:
       history  = >= 1 earlier record and Historical confidence >= 0.3
       evidence = history and OOD < 1 and calibrated interval
       risk >= tau_flag = 0.2686 and history                                -> FLAG
       risk <= tau_accept = 0.1918, evidence, no Historical warning         -> ACCEPT
       otherwise                                                            -> REVIEW  (abstains without history)
```

**Threshold policy** (development, out-of-fold 2014–2017):
* τ_flag keeps false rejection ≤ 5%.
* τ_accept is the largest value with false acceptance ≤ 40%.

**Display.** The v1 Agronomic Consistency Score is still shown as a consistency score, not a probability.

## 6. Release corrections (no decision or model change)

1. **Claim-risk terminology.** `risk_is_calibrated_probability` is now **false** for every submitted value, with `risk_type` = "claim plausibility score (not a calibrated probability)". The inherited risk model was trained on model-prediction errors, and no claim-specific calibration exists.
2. **Submitted value equal to the model prediction.** The pipeline now passes `candidate_is_claim`. Such a value is decided by the documented claim rule (z = 0) instead of the model-prediction rule.
   * Verified: identical decision and reason to a value 1e-6 away.
   * Batch decisions are unchanged: no saved claim equals the prediction (0 of 1,934).

## 7. Software

* Python 3.11.9 with `requirements-lock.txt`.
* Models are version-checked on load (`pramana/serialization.py`).
* Deterministic: the same inputs always give the same decision.
* Engine scoring 0.017 ms per case; single-case API verification 74 ms median.

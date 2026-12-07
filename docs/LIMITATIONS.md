# Final limitations and future work (v2.3 research release, updated by the final validation cycle)

> **Update 2026-12-05:** `docs/final/LIMITATION_RESOLUTION_MATRIX.md` gives the status of every item after the final validation cycle.
> * **Now resolved:** post-2017 rainfall data (IMD gridded data acquired), and NASA POWER and SoilGrids provenance (verified).
> * **Now improved:** a limited independent evaluation on 2023–25 exists (`docs/final/FINAL_VALIDATION_REPORT.md` §4.3).
>
> Rows below that are superseded are marked ⟶.

**Categories:** **(L)** acceptable documented limitation of the evaluated scope · **(N)** negative experimental finding · **(B)** genuine unresolved blocker.

## 1. Data

| | Limitation | Consequence |
|---|---|---|
| L | State × crop × season × year official yields (DES APY). Not field or district level. | Claims are limited to state-level verification of official statistics and model predictions |
| L ⟶ RESOLVED | IMD sub-division rainfall ends in 2017. ⟶ Official IMD 0.25° gridded rainfall and 1° Tmax for 1997–2024 were acquired and reduced to states (`data/external/imd_gridded/`). They were tested in the verifier (no gain) and are not part of the frozen system. | 2018–2022 has no rainfall evidence. The Weather agent cannot be evaluated after 2017. |
| L | Soil evidence is limited to user-supplied soil tests. SoilGrids is excluded, and Soil Health Card N/P/K exist only for 2023–25. | The Soil agent rarely contributes; ablation shows no effect |
| B ⟶ RESOLVED | NASA POWER and SoilGrids provenance unverified. ⟶ Verified from the live official APIs on 2026-12-05 (`reports/tables/final/provenance_recheck.json`). Both remain excluded (no benefit). | Excluded from the primary system. Re-run `scripts/verify_refetch.py` on an internet-connected machine before any reuse. |
| B | Licences of the Kaggle base-paper files and of the ECOCROP copy are unverified | Do not redistribute those raw files publicly. `FINAL_DATASET_MANIFEST.csv` tells readers where to obtain them. |
| L | Official yields can themselves be wrong (v1 district review) | Some apparent verifier errors may be label errors |

## 2. Prediction

| | Limitation |
|---|---|
| N | The machine-learning gain over carrying the official history forward is small (≈ 0.9 MAPE points); weather and soil add nothing measurable at state level |
| L | New regions without yield history cannot be predicted meaningfully. The crop-average placeholder is labelled "not evidence", and the engine abstains. |
| N | The base paper's published MAE is not reproduced |

## 3. Interval

| | Limitation |
|---|---|
| L | Coverage depends on exchangeability. Year-wide shocks (2015 drought) break it, giving < 79% that year for every variant. 2018–22 was conservative (86.1%). |
| L | Records with fewer than 3 earlier observations under-cover (≈ 63–66%). They are labelled and never ACCEPTED. |

## 4. Verification

| | Limitation |
|---|---|
| N | Ranking of real prediction errors is limited: AUROC ≈ 78 in development and 73.5 on 2018–22. Most unreliable predictions are sudden single-season shocks that history cannot foresee. |
| N | FLAG recall is low (10.7%) and false acceptance remains 52% on 2018–22 |
| L | Calibration does not transfer across error regimes: v2.3 over-predicts risk on 2018–22 (12.0% vs 7.35%), which errs on the conservative side |
| L | **Unsupported evidence patterns:** 103 of 1,020 cases (2018–22) have patterns with too little calibration data. Their risk is labelled "risk score", not a probability. 23 were accepted, 2 of them unreliable. See the alternative below. |
| L | **Submitted-value risk** is a plausibility score, not a calibrated probability: no claim-specific labelled data exist beyond injected errors |
| L | The injected entry-error typology is synthetic; real entry-error rates are unknown |
| B ⟶ IMPROVED | **No genuinely untouched evaluation of v2.3.** ⟶ A pre-registered evaluation on 132 unseen 2023–25 official records now exists. It is limited: 11 unreliable cases, 5 crops, major states. |
| L | Verification is predictor-specific (M6-H); no cross-predictor evaluation of v2.3 |

### The availability-aware abstention alternative (V6): documented, not adopted

**What it does.** It returns REVIEW for every model prediction whose evidence pattern has fewer than 100 calibration cases or fewer than 10 unreliable cases, unless a veto applies.

**Development evidence (forward-chained 2008–2017, chosen before the benchmark)**
* Coverage −3.6 points (69.2% → 65.6%).
* False acceptance −2.2 points (36.7% → 34.5%).
* FLAG recall −10.6 points, because unsupported patterns can no longer be FLAGGED.

The pre-written rule required a coverage cost of ≤ 2 points, so V6 was **not selected**.

**Benchmark (2018–22, for information only).** False acceptance 49.3% vs 52.0%; coverage 77.5% vs 79.7%; FLAG recall 6.7% vs 10.7%.

**Not re-chosen after seeing these numbers.** Choosing V6 now would be selection on an inspected period.

**When to use it.** It is available as a configuration switch (`V23Settings.abstain_unsupported = True`). It suits deployments where wrongly accepting a poorly documented record costs more than the extra review work. Its benefit must be confirmed on a new period.

## 5. Agents

| | Limitation |
|---|---|
| L | Heat thresholds (literature: daily Tmax or degree-days) cannot be applied to the monthly data available. They are advisory only, and inactive because NASA data are excluded. |
| B | No expert agronomic review of thresholds or hard cases |
| N | The Crop Requirement, Weather and Soil agents carry no measurable signal about real prediction errors. They remain for contradiction checks and explanation. |
| L | KNOWN-1: a v2.2 shared-code change alters one v1-baseline comparison decision when v1 tables are regenerated. v2.2 and v2.3 are unaffected. |

## 6. Software and platform

| | Limitation |
|---|---|
| B | Not executed on the team's Windows PC (not connected to any session). Linux, Python 3.11.9, locked versions only. Commands: `docs/final/FINAL_TEST_AND_REPRODUCIBILITY_REPORT.md` §5. |
| L | Pickled models are version-locked by design. Other major / minor library versions are refused with a clear message. |

## 7. Future work (outside the evaluated scope; not required for the current claims)

1. **External confirmation.** Evaluate the frozen v2.3 on crop years 2023 onward once DES publishes them. This is the only way to remove blocker B (no untouched v2.3 test).
2. **Post-2017 rainfall.** IMD gridded daily rainfall 0.25° would restore the Weather agent and allow degree-day heat checks.
3. **Cross-predictor verification.** Train the risk model on errors of several predictors (e.g. base-paper GBR, M6-H) to test a model-agnostic claim.
4. **Claim-specific calibration.** This needs real labelled entry errors, e.g. from DES revision records.
5. **District-level extension** with the same protocol.
6. **Shock-aware risk.** Year-level drought indicators or early-season information, which may help the sudden-drop cases that dominate false acceptance.
7. **Expert review** of thresholds and of the hardest cases; re-verification of NASA POWER and SoilGrids.

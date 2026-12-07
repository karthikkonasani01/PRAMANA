# PRAMANA — Project Audit Report

**Project:** PRAMANA: A Multi-Agent Agronomic Verification Framework for Reliable Crop-Yield Prediction
**Team:** Ayesha Farheen, Konasani Karthik, Kumbha Sirisha · Guide: Mr. Vinay Kumar
**Base paper:** "Incorporating Meteorological Data and Pesticide Information to Forecast Crop Yields Using Machine Learning", IEEE Access, 2024, DOI 10.1109/ACCESS.2024.3383309
**Audit date:** 1 December 2026

---

## 0. Scope, method and limits of this audit

* **What was audited.** This audit covers a complete copy of `PRAMANA_PROJECT` taken from the team's PC on **28 November 2026**, after the 3D web app was merged in. That copy has 139 files, excluding `.venv`. The PC could not be reached on the audit date, so **any change made after 28 November is not covered.**
* **What was done.**
  * Every source file, configuration, report and table was read.
  * Raw-file checksums were recomputed.
  * The test suite was run.
  * Key numbers were recomputed from the saved models (`models/*.joblib`) and the processed dataset.
  * No file in the project was changed and no model was retrained or overwritten. The retraining test only refits in memory.
* **Who built it.** The code was written with AI coding assistants: Claude in this chat, and Claude Code in the team's IDE. Those are *development tools*. None of them runs inside PRAMANA. See §6.1.
* **Independence.** This audit was done by the same assistant that wrote most of the code. To limit self-grading, every number below was taken from a generated table or recomputed during the audit. Each number is marked as one of:
  * **[R]** read from `reports/`;
  * **[A]** recomputed during this audit;
  * **[P]** read from the base paper PDF;
  * **UNVERIFIED** — could not be confirmed.
* **Independent data check was not possible.** The NASA POWER and ISRIC SoilGrids web services both refused automated access from the audit environment (robots.txt). The API values could therefore not be fetched again and compared. Indirect checks were done instead (§4).

---

## 1. Executive summary

PRAMANA is a working, tested and reproducible software system. It does three things:

1. It predicts state-level crop yield in India with a gradient-boosting model.
2. It checks each prediction with four rule-based "agents": Historical, Crop Requirement, Weather and Soil.
3. A deterministic engine combines the agent scores into an Agronomic Consistency Score (ACS) and a decision: ACCEPT, REVIEW or FLAG.

All of this is implemented. The API and both web front-ends call the real model. Saved results reproduce exactly from the saved model **[A]**. On the audit machine, 77 of 78 tests pass. The one failure comes from a different numpy version and OS, not from a bug (§10).

**Base paper.** The reproduction matches the paper's headline R² (tuned GBR test R² 99.99% vs 99.98% reported) **[R][P]**. MAE does not match: 0.061 t/ha against the paper's 0.0182 t/ha, about 3.4× larger. The reproduction also shows why the near-perfect score happens: in the paper's random split, 100% of test rows have an exact copy in the training data **[R]**. With leakage-aware splits the same model drops to:

* 98.4% R² under crop-year GroupKFold, the same MAPE as a "crop mean only" baseline;
* 94.8% R² on the later years 2009–13.

**Enhanced model.** The model on the new state-level dataset reaches **test R² 92.1%, MAPE 16.4%** for 2012–14 **[A]**. The base paper's inputs score 70.3% on the same split **[A]**. However, this audit found that **a naive "same yield as last year" forecast does slightly better on the same test set: R² 93.5%, MAPE 13.7% [A]**. About 92% of the model's feature importance comes from past-yield features **[R]**. So the 92.1% must not be presented as a weather or soil-driven gain. It mainly reflects that yields are persistent from year to year.

**Verification layer.** PRAMANA catches 99.8% of the injected contradictions. Examples include unit errors, impossible weather or soil, the wrong season, and a bumper harvest claimed in a drought **[R]**. But these cases were created with the same agronomic limits the agents check, so the result is partly circular (§9.2). On **real** prediction errors, the evidence is weaker:

* PRAMANA ranks unreliable predictions only slightly better than chance: AUROC 60.6% **[R]**.
* It flags 25% of the predictions that are more than 30% wrong.
* It rejects 6.5% of good predictions, above the 5% target.
* Simpler single-signal checks rank real errors better: the historical range alone scores AUROC 69.6% and the conformal interval alone 66.4% **[R]**.
* Accepted predictions are modestly more accurate than all predictions: MAPE 15.4% vs 16.4% **[R]**.

**Overall.**

| | Estimate |
|---|---|
| Weighted project completion (§13) | **≈ 75%** |
| Implementation | ≈ 90% |
| Experimental validation | ≈ 60% |
| Publication readiness | ≈ 35% (no manuscript yet; key comparisons missing) |

---

## 2. Complete project architecture

### 2.1 Data flow

```
data/raw/ (11 source files, SHA-256 in data/raw/SOURCES.md)
  │
  ├─ scripts/01_reproduce_base_paper.py ──► reports/STAGE1_REPRODUCTION.md, tables/stage1_*
  │      uses pramana/data/base_dataset.py, pramana/models/baseline_paper.py
  │
  ├─ scripts/02_build_dataset.py ─► data/processed/pramana_state_dataset.csv (2,996 rows × 41 cols)
  │      pramana/data/integrate.py (+ district.py, sampling_points.py; nasa_power.py/soilgrids.py define fetch rules)
  │
  ├─ scripts/03_train_models.py ─► models/pramana_baseline.joblib, pramana_enhanced.joblib, tables/stage3_*
  │      pramana/models/yield_model.py
  │
  ├─ scripts/04_evaluate.py ─► models/pramana.joblib, models/engine_calibrated.yaml, reports/RESULTS.md, tables/stage6_*
  │      pramana/pipeline.py, agents/*, engine/verification_engine.py, evaluation/{scenarios,metrics,experiments}.py
  │
  ├─ scripts/05_build_demo.py ─► dashboard/pramana_demo.html (offline demo, precomputed)
  ├─ scripts/06_district_review.py ─► reports/DISTRICT_REVIEW.md, tables/stage7_*
  └─ run_all.py runs 01→06, then pramana/evaluation/summary.py writes README/CHECKPOINTS tables

Serving:  uvicorn pramana.api.app:app
  /            → frontend/ (3D web app, Three.js)       /classic → dashboard/index.html
  /api/meta, /api/case, /api/verify, /api/runs, /api/runs/{id}, /api/provenance, /api/presets, /api/results
```

### 2.2 File-by-file purpose

| Path | Purpose | Inputs → outputs | Status |
|---|---|---|---|
| `run_all.py` | Runs the six stage scripts in order and records timing (l.18–25, 46–55) | raw data → all of `models/`, `reports/` | Complete |
| `pramana/config.py` | Paths and YAML loaders | — | Complete |
| `pramana/data/base_dataset.py` | Base-paper Kaggle file: filter to India, remove duplicates, IQR outlier removal | `yield_df.csv` → 3,142 rows | Complete |
| `pramana/data/integrate.py` | Builds the state × crop × season × year dataset. APY aggregated from districts (l.30–54); history features from earlier years only (l.61–98); joins IMD, NASA POWER, SoilGrids and pesticides | raw files → processed CSV | Complete |
| `pramana/data/district.py` | Bottom-up district expectation and record-quality checks (carried forward, uniform factor, outliers, missing districts, area jumps, composition) | district APY → features, record categories | Complete |
| `pramana/data/sampling_points.py` | 53 cropland locations (1–3 per state) used for NASA POWER and SoilGrids | — | Complete, but locations are hand-picked (UNVERIFIED as representative) |
| `pramana/data/nasa_power.py`, `soilgrids.py` | Fetch and aggregation rules for the two APIs | API JSON → CSV rows | Complete; tested offline against saved responses |
| `pramana/models/baseline_paper.py` | Base-paper models YMLR, YK-NN, YGBR; default and tuned settings (l.54–67); random 80/20 split, seed 42 (l.116–117); KFold and GroupKFold | 3,142 rows → metrics | Complete |
| `pramana/models/yield_model.py` | Baseline, weather+soil and enhanced feature sets (l.35–59); log-yield target; quantile interval; kNN out-of-distribution score (l.108–115, 131–139); counterfactual "normal weather" prediction (l.141–151) | processed CSV → models | Complete |
| `pramana/agents/yield_agent.py` | Point prediction plus conformal calibration of the 80% interval on the validation years (l.32–43) | model → candidate, interval, ood | Complete |
| `pramana/agents/historical_agent.py` | Theil–Sen trend z-score, volatility, historical envelope, year-on-year change, district evidence | APY history (earlier years) | Complete |
| `pramana/agents/crop_requirement_agent.py` | Season validity, ECOCROP temperature, terminal heat, frost, water need adjusted for irrigation, yield ceiling, suitability vs yield | configs/crop_requirements.yaml | Complete |
| `pramana/agents/weather_agent.py` | Plausibility, IMD vs NASA agreement, anomaly z-scores, IMD rainfall categories, direction of the weather response | IMD, NASA POWER, model counterfactual | Complete |
| `pramana/agents/soil_agent.py` | Plausibility, pH vs ECOCROP, fertility (organic carbon; N/P/K only from a field test), moisture, soil vs yield | SoilGrids / user soil test | Complete; P and K have no data source (§4) |
| `pramana/engine/verification_engine.py` | ACS formula and decision rules (l.108–138) | agent reports → decision | Complete |
| `pramana/pipeline.py` | Wires the model, agents and engine; weather–history reconciliation; timings; the "what moved the prediction" explanation | — | Complete |
| `pramana/evaluation/scenarios.py` | Normal, noisy and contradictory test cases; labels (l.20–22, 40–41) | split data → cases | Complete |
| `pramana/evaluation/metrics.py` | Decision metrics and threshold calibration (l.81–109) | — | Complete |
| `pramana/evaluation/experiments.py` | Baselines (CQR, Isolation Forest, rules-only, history-only), ablations, sensitivity | — | Complete |
| `pramana/evaluation/summary.py` | Writes summary tables into README and CHECKPOINTS | reports/tables → md | Complete |
| `pramana/api/app.py` | FastAPI service: input validation (pydantic), verify, saved runs, provenance | model → JSON | Complete |
| `frontend/` | 3D web app (Three.js globe, check form, history, compare, results; English/Kannada) | calls `/api/*` only (app.js l.2, 20–30) | Complete |
| `dashboard/index.html` | Original one-page dashboard (served at `/classic`) | `/api/*` | Complete |
| `dashboard/pramana_demo.html` | **Offline demo with precomputed results embedded**; does not call the model | built by script 05 | Complete; demo only, must not be shown as live |
| `configs/*.yaml` | Engine weights and penalties, crop requirements and ceilings, state → IMD sub-division map, season windows | — | Complete |
| `notebooks/PRAMANA_walkthrough.ipynb` | 16 cells (8 code, all with outputs) | — | Complete |
| `tests/` | 78 collected tests in 9 files (§10) | — | Complete |
| `reports/` | Generated Markdown reports, 10 figures, 37 tables | — | Complete; generated, not hand-written |

**Not found:** no empty folders, no placeholder modules, no `TODO` stubs in the code. There are two hard-coded demonstration inputs, both evaluated by the real engine:

* the contradiction example on the 3D site's home page (`frontend/app.js` l.186–190, a claim of 1.6 t/ha for Uttar Pradesh sorghum, Kharif 2014);
* the API presets (`pramana/api/app.py`, `PRESETS`).

The yield ceilings and heat thresholds in `configs/crop_requirements.yaml` (l.12–19, 30–93) are **expert-set constants**, not learned values (§6.3).

---

## 3. Dataset provenance

| # | Local file | Original source (organisation) | URL / endpoint | How obtained | Acquired | Rows × cols | Coverage | Licence |
|---|---|---|---|---|---|---|---|---|
| 1 | `data/raw/base_kaggle/yield_df.csv` | Kaggle "Crop Yield Prediction Dataset" (patelris), built from FAOSTAT and World Bank | https://www.kaggle.com/datasets/patelris/crop-yield-prediction-dataset | Copied from a public mirror; the mirror URL **was not recorded** | UNVERIFIED | 28,242 × 8 [A] | 101 countries, 1990–2013, 10 crops; India: 4,048 rows, 8 crops | UNVERIFIED (see the Kaggle page) |
| 2 | `base_kaggle/pesticides.csv`, `rainfall.csv`, `temp.csv`, `yield.csv` | Same Kaggle dataset (FAOSTAT / World Bank tables) | same | same | UNVERIFIED | 4,349×7, 6,727×3, 71,311, 56,717 [A][R] | global | UNVERIFIED |
| 3 | `district_apy/crop_production_district.csv` | Directorate of Economics & Statistics, Ministry of Agriculture, via data.gov.in | https://www.data.gov.in/catalog/district-wise-season-wise-crop-production-statistics-0 | Public mirror (same file as Kaggle "Crop Production in India", abhinand05); mirror URL not recorded | UNVERIFIED | 246,091 rows [R] | India, all districts, 1997–2015 (2015 partial, dropped) | Government Open Data License – India |
| 4 | `imd_rainfall/subdiv_rainfall_1901_2015.csv` | India Meteorological Department via data.gov.in | https://data.gov.in/resource/sub-divisional-monthly-rainfall-1901-2017 | Public mirror (Kaggle "Rainfall in India", rajanand) | UNVERIFIED | 4,116 × 19 [A] | 36 sub-divisions, 1901–2015 | GODL-India |
| 5 | `imd_rainfall/district_rainfall_normal.csv` | IMD via data.gov.in | same release | same | UNVERIFIED | 641 × 19 [A] | district normals | GODL-India |
| 6 | `ecocrop/EcoCrop_DB.csv` | FAO ECOCROP | https://www.fao.org/land-water/resources/tools/databases/ecocrop/en ; CSV from https://github.com/OpenCLIM/ecocrop | Downloaded from the GitHub mirror | UNVERIFIED | 2,568 rows [R] | 2,568 species | FAO terms; mirror licence UNVERIFIED |
| 7 | `nasa_power/nasa_power_state_season_1995_2015.csv` | NASA Langley POWER Project | https://power.larc.nasa.gov/api/temporal/monthly/point (community AG, API v2.10.1) | Monthly point API at 53 locations, aggregated by `pramana/data/nasa_power.py` | "November 2026" [R]; exact date not recorded | 693 × 22 [A] | 33 states, 1995–2015 | Public; credit line in SOURCES.md |
| 8 | `soilgrids/soilgrids_points_0_30cm.csv` | ISRIC SoilGrids 2.0 (Poggio et al. 2021, *SOIL* 7:217–240) | https://rest.isric.org/soilgrids/v2.0/properties/query | REST API at 53 locations, aggregated by `pramana/data/soilgrids.py` | "November 2026" [R] | 53 × 11 [A] | 0–30 cm, one value per location | CC BY 4.0 |
| 9 | `data/processed/pramana_state_dataset.csv` | **Derived** from files 2–8 | — | `scripts/02_build_dataset.py` | generated | 2,996 × 41 [A] | 32 states, 8 crops, 6 seasons, 1997–2014 | derived |
| 10 | `data/processed/apy_implausible_records.csv` | **Derived**: 7 state records outside plausible limits | — | integrate.py l.48–54 | generated | 7 rows | — | derived |

**Checksums.** The SHA-256 of all 11 raw files, recomputed during the audit, **match** the values recorded in `data/raw/SOURCES.md` **[A]**. This proves the files have not changed since they were recorded. It does **not** prove they match the original publisher's copy. Nobody has compared them against an official download yet.

### 3.1 The sources named in the brief

| Source | Used? | How |
|---|---|---|
| FAOSTAT | **Indirectly** | Only through the Kaggle patelris file (yield, pesticides). Never downloaded directly. Pesticides enter the PRAMANA models as a **national** yearly total, identical for every state. |
| World Bank | **Indirectly** | Only through the same Kaggle file (rainfall, temperature). In that file India's rainfall is a **constant 1,083 mm** for every year [A]. |
| Kaggle patelris | **Yes** | Stage 1 reproduction only. Not used by the PRAMANA models (different granularity). |
| data.gov.in | **Yes** | District APY (yields, area, production) and IMD rainfall. These are the core of PRAMANA. |
| NASA POWER | **Yes** | Temperature, Tmax, Tmin, humidity (RH2M), solar radiation (ALLSKY_SFC_SW_DWN), root-zone soil wetness (GWETROOT), rainfall. |
| ISRIC SoilGrids | **Yes** | pH, organic carbon, total N, clay, sand, CEC. |

### 3.2 Which soil and weather variables actually exist

| Variable | Available? | From | Nature |
|---|---|---|---|
| Soil pH | Yes | SoilGrids | **Modelled** (machine-learning map), not a measurement. One value per state, the mean of 1–3 points. |
| Soil nitrogen | Partly | SoilGrids **total N (g/kg)** | Modelled. It is **not** "available N (kg/ha)", which is what Indian soil-test ratings use. Available N is accepted only from a user's field test (`soil_agent.py` l.99–104). |
| Phosphorus | **No** | — | Only if a user types a Soil Health Card value. No dataset contains P. |
| Potassium | **No** | — | As for P. |
| Soil moisture | Partly | NASA POWER GWETROOT | A **model/satellite estimate** (0–1 wetness), not measured moisture. |
| Humidity | Yes | NASA POWER RH2M | Reanalysis-derived, not station data. |
| Solar radiation | Yes | NASA POWER ALLSKY_SFC_SW_DWN | Satellite-derived. |
| Rainfall | Yes | IMD (gauge-based, primary) and NASA (secondary) | IMD is observation-based. |

**Nothing in the dataset is synthetic or imputed in place of an observation**, with two exceptions:

* history features fall back to the 3-year mean and then to the training-years crop mean, and are flagged with `*_missing` (integrate.py l.74, 96–98);
* the **test scenarios** are deliberately synthetic (noisy and contradictory variants of real records, §9).

---

## 4. Dataset authenticity assessment

| File | Verdict | Evidence |
|---|---|---|
| Kaggle patelris | **Genuine (high confidence)** | Its row count, the India subset and the cleaning steps reproduce the paper's counts exactly: 28,242 → 4,048 → 3,384 (664 duplicates) → 3,142 (242 outliers) **[R][P]**. The constant India rainfall of 1,083 mm is a known property of that public file. |
| data.gov.in APY | **Genuine (high confidence)** | 246,091 rows; district names, seasons and years have the published structure. Known reporting artefacts are present, such as yields carried forward and one factor applied to every district (`reports/DISTRICT_REVIEW.md`). The mirror URL was not recorded, so the exact copy is UNVERIFIED against data.gov.in. |
| IMD rainfall | **Genuine (high confidence)** | Standard 36-sub-division file with IMD spellings (e.g. "MATATHWADA"). The 2002 and 2009 droughts appear. |
| NASA POWER | **Likely genuine; not independently re-verified** | (1) `tests/test_fetch_definitions.py` l.22–30 rebuilds a shipped row byte-for-byte from a saved API answer (`tests/fixtures/nasa_power_andhra_1995_1996.json`). This checks the aggregation code; it does **not** prove the saved answer came from NASA. (2) Kharif rainfall from NASA agrees with the independent IMD gauge data: Pearson r = 0.66 (log scale 0.78), and year-to-year anomalies correlate at 0.58 within states, n = 464 **[A]**. Fabricated values would not track IMD like this. (3) Values fall in physically plausible ranges: Kharif mean temperature 12.6–35.1 °C, radiation 12.6–23.2 MJ/m²/day, RH 38–93% **[A]**. A live re-fetch was blocked (robots.txt). |
| SoilGrids | **Likely genuine; not independently re-verified** | Ranges are plausible for Indian topsoils: pH 4.9–8.9, organic carbon 4.7–48.6 g/kg, clay 18–49% **[A]**. The fetch-rule test (l.33–47) rebuilds row 1 from a raw answer that is **written into the test file**, so it checks arithmetic, not origin. A live re-fetch was blocked. |
| FAO ECOCROP | **Genuine** (copied from the OpenCLIM mirror) | Crop parameters in `configs/crop_requirements.yaml` are copied from this file. |

**Recommended action.** On a machine with internet access, re-run `python scripts/fetch_nasa_power.py` and `python scripts/fetch_soilgrids.py`, then compare the output with the shipped files. Also record the exact mirror URLs and download dates for files 1–6. Until then, the NASA and SoilGrids files should be described as *"downloaded via the official APIs; aggregation verified; values not yet independently re-fetched"*.

### 4.1 Integration

| Aspect | Detail |
|---|---|
| Join key | state × crop × season × year (integrate.py docstring l.1–14) |
| Spatial resolution | **State.** District APY is summed to state (l.42–46); minimum area filter. IMD state value = simple mean of its sub-divisions, **not area-weighted** (configs/states.yaml l.8–9). NASA and SoilGrids state value = mean of 1–3 points. |
| Temporal alignment | Weather is aligned to each crop's own season window: Kharif Jun–Sep, Rabi Oct–Mar, Summer Mar–May, Whole Year Jan–Dec |
| Join coverage | 3,003 state records → 7 implausible removed → **2,996**. Missing rain 0, NASA 0, soil 0 [R stage2_build_log.json]. Duplicate keys: **0** [A]. |
| Units | Yield t/ha (production t / area ha); rainfall mm; temperature °C; RH %; radiation MJ/m²/day; soil pH (H₂O), organic carbon (g/kg in raw, % in processed), N g/kg, clay and sand %, CEC cmol(+)/kg. The Kaggle yield is hg/ha, converted to t/ha in stage 1. |
| Known mismatches | Some IMD sub-divisions span two states (e.g. Konkan & Goa). Telangana appears in APY before 2014 and is mapped to the "TELANGANA" sub-division. Pesticides are national only. |
| Splits | Train 1997–2009 (2,210), validation 2010–11 (343), test 2012–14 (443) [A] |
| Crops | Rice 870, Maize 637, Potato 372, Sorghum 358, Wheat 347, Soybean 185, Sweet potato 137, Cassava 90 [A] |

---

## 5. Model performance comparison

### 5.1 Base paper reproduction (Kaggle file, 3,142 India rows, 8 crops, full one-hot = 11 inputs)

| Item | Paper [P] | Reproduced [R] | Match? |
|---|---|---|---|
| Rows: original / India / after duplicates / after outliers | 28,242 / 4,048 / 3,384 / 3,142 | identical | **Yes** |
| Crops | "six" (text) | 8 in the file | No: the paper's text and its data disagree |
| Period | 1990–2013 | 1990–2013 | Yes |
| Tuned YGBR train R² / MAE | 99.99% / 0.0160 t/ha | 99.993% / 0.0446 t/ha | R² yes; **MAE 2.8× higher** |
| Tuned YGBR test R² / MAE | 99.98% / 0.0182 t/ha | 99.986% / 0.0614 t/ha | R² yes; **MAE 3.4× higher** |
| Default YGBR test R² | 99.13% | 99.83% | Close |
| YK-NN test R² (default → tuned) | 99.11 → 98.29 | 98.98 → 99.01 | Close |
| YMLR test R² | 96.76 → 96.13 | 98.35 → 98.35 | Higher than the paper |
| Input count | n = 10 | 11 (full one-hot) | Deliberate: n = 10 (dropped dummy) gives ~85% R² and does not reproduce the paper (baseline_paper.py l.40–44) |

* **Settings.** Random 80/20 split, `random_state=42` (baseline_paper.py l.116–117). Tuned YGBR: `learning_rate=0.5, n_estimators=150`. Tuned KNN: k = 3 (l.59–61).
* **Seed stability.** Over 10 seeds, test R² = 99.991 ± 0.003% **[R]**.
* **Verdict.** The R² values are reproduced. The **MAE is not**, and the reason is UNVERIFIED (possibly a different unit or scaling in the paper). Report this honestly.

**Leakage in the paper's protocol [R]:**

* **Duplicate / twin leakage.** 100% of test rows have an exact copy (same crop, year and yield) in training. Each crop-year yield appears about 19 times, once per temperature station.
* **Preprocessing leakage (minor).** IQR outlier removal runs on the full data before splitting, as the paper describes.
* **Leakage-aware results for the tuned YGBR:**

| Protocol | YGBR R² | Notes |
|---|---|---|
| Paper: random 80/20 | 99.99% | |
| GroupKFold by crop-year | 98.36% | MAPE 9.8%, equal to a crop-mean baseline with **no weather at all** (98.22% R²) |
| Temporal (test 2009–13) | 94.75% | MAPE 16.6% |

The paper's apparent skill comes mostly from crop identity and duplicate rows.

### 5.2 PRAMANA yield models (state-level dataset, temporal split; all recomputed from saved models [A])

| Model | Inputs | Learner and key settings | Train R² / MAE / MAPE | Test (2012–14, n=443) R² / MAE / RMSE / MAPE |
|---|---|---|---|---|
| Baseline (base-paper inputs) | crop, annual rain, annual mean temp, national pesticides | GradientBoosting, 300 trees, lr 0.05, depth 3, seed 42 | 84.1% / 1.029 / 30.0% | **70.3%** / 1.549 / 3.053 / 31.1% |
| Weather + soil (no recent yields) | + state, season, year, season weather, soil | GradientBoosting, 600 trees, lr 0.05, depth 4 | not recomputed | 82.0% / 1.183 / 2.373 / 25.0% [R] |
| **Enhanced (PRAMANA)** | + last year's yield, 3-year mean, district expectation, missing flags (24 numeric + 3 categorical) | HistGradientBoosting, 600 iterations, lr 0.05, 15 leaves, min leaf 10, seed 42 | 98.3% / 0.277 / 7.5% | **92.1%** / 0.736 / 1.575 / 16.4% |
| *Naive: last year's yield* (audit) | `lag1_log` only | none | — | **93.5%** / — / — / **13.7%** |
| *Naive: 3-year mean* (audit) | `mean3_log` only | none | — | **93.7%** / — / — / 14.3% |

* **Within-crop test R² (enhanced) [A]:** Cassava 84, Sweet potato 89, Wheat 77, Potato 72, Maize 70, Rice 63, Sorghum 36, Soybean 24. Pooled R² is inflated by large differences *between* crops.
* **Feature importance [R]:** 3-year average 48%, last year 25%, district expectation 19%, crop 3%. All weather and soil features together: about 4%.
* **80% interval coverage [R]:** 80.5% on validation (the calibration set); 77.2% on test, slightly under nominal.
* **Validation protocol.** Hyperparameters were chosen on the 2010–11 validation years. There was **no cross-validation** for the enhanced model; one temporal split was used.
* **Leakage checks.** Covered by `tests/test_data_and_leakage.py`, which checks that history features use only earlier years and that the model and Historical agent never see the test years. **No temporal leakage was found [A: tests pass].**
* **Overfitting.** The train/test gap (MAPE 7.5% → 16.4%) shows some overfitting. Validation and test are consistent with each other (14.1% vs 16.4%).
* **Geographical holdout: not implemented.** There is no leave-one-state-out evaluation. 30 of the 443 test rows have a crop-state-season combination never seen in training [A], but they are not reported separately.

**The key honest point.** The enhanced model **does not beat a naive persistence forecast** on R² or MAPE. Its added value over persistence is UNVERIFIED and has not been reported anywhere in `reports/`. This must be addressed before any accuracy claim (§14).

---

## 6. Multi-agent implementation status

### 6.1 Development agents vs PRAMANA agents

* **Development agents.** Claude in this chat and Claude Code in the IDE wrote and edited the code. They are **not part of the system**.
* **PRAMANA agents.** These are five deterministic Python classes. **No LLM runs at inference time** (`verification_engine.py` l.17–18). "Agent" here means *a separate evidence source with its own checks and score*. It does not mean an autonomous AI agent.

### 6.2 The five agents

| Agent | File | Evidence source | Main logic | Output | Vetoes (CRITICAL) | Missing data | Independent? |
|---|---|---|---|---|---|---|---|
| Yield Prediction | `agents/yield_agent.py` | Trained model | Prediction; conformalized quantile interval (Romano et al. 2019): calibration offset q at the ⌈(n+1)·0.8⌉/n quantile of validation scores (l.32–43); kNN out-of-distribution percentile | candidate, interval, rel_width, ood → **uncertainty penalty** (not a weighted score) | none | n/a | Not a verifier; it is the thing being verified |
| Historical Evidence | `agents/historical_agent.py` | APY history (earlier years only) plus district records | Theil–Sen trend, MAD robust z: score falls from 1 at abs(z)=2 to 0 at abs(z)=7 (l.96); district deviation (l.123); year-on-year ratio 1.5–3.5 (l.150); volatility (l.220); envelope (l.234–240) | score, confidence = min(1, n/years_full) × (1 or 0.35) (l.206) | outside 2.5× the max or below 0.25× the min of the series (l.240); invalid candidate (l.196) | Abstains with no history (l.203) | **Partly.** The enhanced model already uses the same history as inputs (§9.3). |
| Crop Requirement | `agents/crop_requirement_agent.py` | FAO ECOCROP, DES irrigation shares, literature heat thresholds, expert yield ceilings | trapezoid temperature suitability; terminal heat (l.93); frost (l.106); water need × rainfed dependency (l.118); ceiling ramp 0.8–1.2 (l.134) | score | temperature outside crop limits (l.79); above yield ceiling (l.136); invalid season | Abstains if crop unknown (l.53) | Yes (no history) |
| Weather | `agents/weather_agent.py` | IMD, NASA POWER, training-year climatology, model counterfactual | plausibility (l.86); IMD–NASA agreement (l.99); anomaly z ramp 3→8 (l.114); IMD rainfall categories; drought ramp 20–60% deficit × rainfed dependency (l.143); prediction must not exceed the normal-weather prediction in a stressful season (l.169) | score | physically impossible values (l.86); anomaly > 6σ (l.116) | Per-check skipping lowers confidence | Partly (uses the model's counterfactual) |
| Soil | `agents/soil_agent.py` | SoilGrids state averages (confidence capped at 0.5) or a user field test (full confidence) | plausibility (l.74); pH trapezoid (l.83); fertility vs Indian soil-test ratings (l.93–112); moisture (l.120–121); soil vs yield | score | impossible values (l.74); pH far outside limits (l.83) | Skips missing items; P and K only from user input | Yes |

### 6.3 Thresholds and their justification

| Threshold | Justification | Status |
|---|---|---|
| ECOCROP ranges (temperature, rain, pH, killing temperature) | Copied from the FAO file | Traceable |
| Heat thresholds | Cited in `configs/crop_requirements.yaml` l.12–16: Lobell et al. 2012 (*Nature Climate Change* 2:186) for wheat > 34 °C; Jagadish et al. 2007 (*J. Exp. Bot.* 58:1627) for rice > 35 °C; Hatfield & Prueger 2015 (*Weather and Climate Extremes* 10:4) | Citations look standard, but whether each number matches its paper is **UNVERIFIED** in this audit. The config itself says "defaults to be refined". |
| Yield ceilings (e.g. Rice 6.5 t/ha) | "Set well above the best Indian state averages" (l.17–18) | **Expert judgement, no citation** |
| Irrigation shares | DES Table 14.4 (2007-08); some marked "assumed" | Partly traceable |
| Fertility ratings | Rajendiran et al. 2020, *Indian Farming* 70(3) | Citation **UNVERIFIED** |
| Ramp end-points (z 2→7, ratios 1.5→3.5, etc.) | Design choices; covered by the sensitivity analysis | Not derived from literature |

**Genuine verification or hard-coded rules?** It is **rule-based verification with real, separate evidence sources**: history, agronomic limits, weather data and soil data. The rules are hand-written, but each one is driven by data. They are not lookups of the expected answer. The vetoes are hard-coded physical or agronomic limits, by design.

---

## 7. Verification engine — mathematical explanation

Defined in `pramana/engine/verification_engine.py` l.3–15 and l.108–138, with parameters in `configs/engine.yaml`.

**Agent score.** Each agent a returns a score s_a ∈ [0,1] (weighted geometric mean of its checks, `agents/base.py`) and a confidence c_a ∈ [0,1] (0 = abstained).

**Weighted score:**

  S = Σ_a w_a·c_a·s_a / Σ_a w_a·c_a   (S = 0.5 if no agent has evidence)

**Uncertainty penalty:**

  U = λ_model·u_model + λ_ood·u_ood + λ_cov·(1 − coverage)

**Score and decision:**

  ACS = clip(S − U, 0, 1)

1. If any agent raises CRITICAL → **FLAG** (veto).
2. Otherwise:
   * ACS ≥ τ_accept → **ACCEPT**, but if ≥ 2 agents raise WARNING → **REVIEW** (corroboration rule);
   * τ_flag ≤ ACS < τ_accept → **REVIEW**;
   * ACS < τ_flag → **FLAG**.

**Terms:**

| Symbol | Meaning |
|---|---|
| u_model | Ramp of the interval's relative width between the validation median and 95th percentile (yield_agent.py l.57–59) |
| u_ood | Ramp of the kNN percentile from 0.90 to 0.99 |
| coverage | Σ w·c / Σ w over active agents |

**Parameters:**

| Parameter | Value | Justification |
|---|---|---|
| w_historical | 0.35 | Prior: the most direct check of an output (engine.yaml l.7–9) |
| w_crop_requirement | 0.25 | Prior |
| w_weather | 0.25 | Prior |
| w_soil | 0.15 | Prior: weakest, state averages only |
| λ_model, λ_ood, λ_cov | 0.10 each | Prior |
| τ_accept, τ_flag | **0.7905, 0.7905** (`models/engine_calibrated.yaml`) | Calibrated on validation years 2010–11 (metrics.py l.81–109). FLAG: highest τ with ≤ 5% of reliable cases flagged. ACCEPT: lowest τ ≥ τ_flag with ≤ 10% unreliable among accepted. |

* **Weights are priors, not learned.** The sensitivity analysis shows FLAG-F1 stays in 81.7–83.0% when one weight changes and in 70–83% under random Dirichlet weights **[R]**.
* **The REVIEW band has collapsed.** τ_accept = τ_flag, so the threshold band is empty. REVIEW now arises **only** from the corroboration rule: 0.5% of normal test cases **[R]**. The calibration used validation cases pooled with synthetic contradictions, which are easy to reject. That makes the "≤ 10% unreliable among accepted" rule easier to meet than it would be on real cases. On real test cases the share is 14.0% **[R]**.
* **Reproducibility.** There is no randomness at decision time. The 200-bootstrap threshold analysis gives τ_accept in 0.761–0.861 and normal-case acceptance in 77.8–89.0% (p5–p95) **[R]**. The audit recomputed three worked examples from the saved model and got exactly the reported results **[A]**:

| Case | Reported | Recomputed |
|---|---|---|
| Maize, Uttar Pradesh, Rabi 2012 | ACCEPT 0.96 | ACCEPT 0.96 |
| Wheat, Haryana, Rabi 2012 | REVIEW 0.84 | REVIEW 0.836 |
| Maize, Tamil Nadu, Rabi 2013 | FLAG 0.72 | FLAG 0.723 |

---

## 8. Base paper versus PRAMANA

| Dimension | Base paper | Our reproduction of it | PRAMANA |
|---|---|---|---|
| Data | Kaggle global file, India, national level, 3,142 rows | same | data.gov.in district → state level, 2,996 records; IMD, NASA, SoilGrids |
| Spatial unit | India (national) | same | State × season |
| Split | Random 80/20 | random, GroupKFold, temporal | Temporal: train ≤ 2009, validation 2010–11, test 2012–14 |
| Headline R² | 99.98% (leaky split) | 99.99% leaky; 98.4% GroupKFold; 94.8% temporal | 92.1% (temporal, harder task) |
| Weather inputs | Annual rain (constant for India), annual temperature, pesticides | same | Season-aligned rain, temperature, extremes, RH, radiation, soil wetness, soil |
| Per-prediction reliability | none | none | ACCEPT / REVIEW / FLAG with evidence; 80% interval |
| Contradiction detection | none | — | 99.8% of injected contradictions flagged (partly circular, §9.2) |

**The R² values cannot be compared.** They come from different datasets, granularity, split types and difficulty. **The claim "PRAMANA is more accurate than the base paper" is not supported.** What *is* supported:

* the base paper's score depends on a leaky split;
* under honest splits its own model is no better than a crop-mean baseline;
* PRAMANA adds a reliability layer the paper does not have.

---

## 9. Research novelty and limitations

### 9.1 Scenario coverage

| Scenario | Evaluated? | Result [R] |
|---|---|---|
| Normal cases (real, test years) | Yes, 443 | ACCEPT 87.4%, FLAG 12.2%. False rejection 6.5% (target 5%). FLAG precision 33.3%, recall 25.0%, F1 ≈ 28.6% (computed). AUROC 60.6%. |
| Noisy inputs | Yes, 443 | False rejection 8.8%, FLAG recall 29.3%, AUROC 58.7% |
| Noise robustness curve | Yes, levels 0–3 | Acceptance 87% → 55% at 3× noise; MAPE of accepted 15.4% → 15.9% |
| Contradictory (synthetic) | Yes, 400 (8 types × 50) | 99.8% flagged; 1 of 400 accepted |
| Missing values | **Only unit-tested** (`test_engine.py::test_abstaining_agent_lowers_coverage_not_the_score`) | No scenario-level evaluation |
| Extreme weather | Partly | Synthetic "drought bumper" 98% flagged; real drought handled by the reconciliation tests. No dedicated real extreme-year evaluation. |
| Unseen years | **Yes** | The whole evaluation is on 2012–14 |
| Unseen regions | **No** | No state holdout |
| Real data-quality errors | Yes, 7 implausible official records | All 7 flagged |

**Pooled metrics.** Normal, noisy and contradictory cases pooled give false acceptance 19.6%, FLAG precision 85.9%, recall 80.3%, F1 83.0%, AUROC 86.0% **[R]**. **These pooled numbers are dominated by the synthetic contradictions and should not be the headline.**

**Prediction coverage.** 87.4% of real test cases are accepted, with MAPE 15.4% vs 16.4% for all cases. On the baseline model PRAMANA accepts only 21.2%, but those reach MAPE 20.3% vs 31.1% **[R]**.

### 9.2 Circular evaluation

* **Normal and noisy labels are independent.** A case is "reliable" if its error is ≤ 15% and "unreliable" if > 30% against the *reported* yield (scenarios.py l.20–22, 40–41). These labels do not use the agents' rules.
* **Contradiction labels are partly circular.** Several contradiction types are built from the **same constants** the agents check:

| Contradiction type | Built from (scenarios.py) | Checked by |
|---|---|---|
| above_ceiling | `yield_ceiling_t_ha`, l.148–150 | Crop Requirement ceiling veto |
| crop_climate | ECOCROP TMAX, l.109–113 | Crop Requirement temperature veto |
| impossible_soil | PHMIN/PHMAX, l.126–135 | Soil pH veto |
| season_mismatch | INVALID_SEASONS, l.37 | Crop Requirement season status |

  A detection rate near 100% on these types is therefore close to guaranteed. It tests that the code works, not that the method generalises. The unit-error and drought-bumper types are less circular: they are caught mostly by the historical and weather evidence.
* **The baselines do not have the same rule knowledge.** In the "PRAMANA vs single-signal" comparison (99.8% vs ≤ 60%), the competing methods lack PRAMANA's rules, so the gap is expected by construction.

### 9.3 Same data, same splits?

Yes. All verifiers are compared on the same test cases, at equal budgets:

* each method flags ≤ 5% of reliable validation cases;
* each method accepts 92% of real cases **[R]**.

**On real cases, PRAMANA is not the best ranker [R]:**

| Method | AUROC, real cases | Risk-coverage AURC |
|---|---|---|
| Historical range only | 69.6% | 12.19 (best) |
| Conformal interval (CQR) only | 66.4% | 13.49 |
| PRAMANA (full) | 60.3% | 13.94 |

PRAMANA's advantage is on contradictions, not on ordinary model errors.

**Redundancy.** The enhanced model is trained on the same yield history the Historical agent uses to check it. This reduces how independent that check is.

### 9.4 Ablation (test years) [R]

| Removed | Contradictions flagged | Real-case unreliable flagged | Real-case AUROC |
|---|---|---|---|
| none (full) | 99.8% | 27.2% | 60.3% |
| Historical agent | 89.5% | 13.6% | 53.7% |
| Weather agent | 88.8% | 23.8% | 59.5% |
| Soil agent | 88.8% | 25.9% | 60.2% |
| Crop Requirement agent | 94.5% | 27.9% | **65.2%** (better without it) |
| Critical vetoes | 89.5% | 27.2% | 60.6% |
| Uncertainty penalty | 98.8% | 17.0% | 57.4% |
| Weather–history reconciliation | **identical to full** | identical | identical |
| Corroboration rule | **identical to full** | identical | identical |

**Reading.** Every agent helps with contradictions. On real errors, only the Historical agent and the uncertainty penalty clearly help. Removing the Crop Requirement agent *improves* real-case ranking. Reconciliation and corroboration have no measurable effect on the test metrics.

### 9.5 Research gaps: addressed vs proposed

| Gap | Status |
|---|---|
| Leakage in the base paper's evaluation | **Addressed and demonstrated** (§5.1) |
| Season-aligned weather and soil inputs | **Implemented**; they add little over yield history (§5.2) |
| Per-prediction reliability with evidence trail | **Implemented**; weak on ordinary errors (AUROC ~60%) |
| Contradiction / data-error detection | **Implemented and evaluated**; partly circular; the 7 real official-record errors are a genuine, non-circular result |
| Calibrated uncertainty (CQR) | **Implemented** (77% test coverage at the 80% target) |
| District-level data-quality review | **Implemented as automated rules** (`scripts/06_district_review.py`). Despite the wording in DISTRICT_REVIEW.md, **no human or farmer field validation was done**. |
| Field-level soil (Soil Health Card N/P/K) | **Proposed only.** API supports user input; no dataset. |
| Unseen-region generalisation | **Not started** |

---

## 10. Software and website testing results

**Test run in the audit environment:** Linux, Python 3.13, numpy 2.5.3, scikit-learn 1.9.1. Runs were saved to a temporary folder, so project files were untouched.

* **77 passed, 1 failed** (78 total) **[A]**.
* **The failure:** `tests/test_determinism.py::test_retrained_yield_model_reproduces_the_saved_one`. It retrains the model and requires bit-identical predictions to `models/pramana.joblib`. The saved model was trained on Windows with numpy 2.4.6 (`requirements-lock.txt`), so floating-point results differ slightly. **Environment-specific, not a code defect.** It is expected to pass with the locked versions; this is UNVERIFIED on the team's PC after the merge.
* **Earlier result on the team's PC:** 75 passed (reported before the web-app merge). **The merged version has not been run on the PC** (UNVERIFIED).

**Coverage by area** (collected tests, including parametrised cases): API 18, agents 15, data and leakage 11, engine 9, district checks 8, calibration 5, fetch rules 5, helpers 5, determinism 2 — total 78.

**No coverage measurement** (`pytest-cov`) has been run, so line coverage is UNVERIFIED.

| Area | Finding |
|---|---|
| Website ↔ model | `frontend/app.js` only calls `/api/*` (l.2, 20–30, 189–190, 335, 355). `/api/verify` runs `Pramana.verify_case` on the saved model. **No mocked values.** The only exception is `dashboard/pramana_demo.html`, an offline page with precomputed results, by design. |
| API validation | Pydantic request model; unknown crop rejected (tested); run IDs must be alphanumeric; the figures path cannot escape its folder (tested) |
| Error handling | API errors are shown in the UI (`showError`); no global exception logging |
| Configuration | YAML in `configs/`; calibrated thresholds in `models/engine_calibrated.yaml`; `/api/provenance` reports model, config and data hashes |
| Reproducibility | Seeds fixed (42; scenario seeds 101/202); `run_all.py` rebuilds everything; checksums for raw data; versions locked |
| Documentation | README, SOURCES.md, generated reports, notebook. **CHECKPOINTS.md "targets" were set from earlier runs of the same code**, so they are regression targets, not pre-registered hypotheses. |
| Browser testing | The 3D site was checked in a headless browser during development. It has not been visually re-checked after the merge on the team's PC (UNVERIFIED). |

---

## 11. Outstanding bugs and research gaps

**Bugs and engineering issues**

1. REVIEW band collapsed (τ_accept = τ_flag = 0.7905). The three-way decision is effectively two-way.
2. False rejection on real test cases is 6.5% (normal) and 8.8% (noisy), above the 5% design rule.
3. Unreliable share among accepted real cases is 14.0%, above the 10% design rule. The rule is only met on validation because synthetic contradictions are pooled in.
4. The determinism test depends on the platform (§10).
5. The 80% interval under-covers on test (77.2%).
6. Mirror URLs and download dates are not recorded for six raw files.
7. `DISTRICT_REVIEW.md` reads as a field review but is fully automated. The wording should be changed.

**Research gaps**

1. No comparison against naive persistence and 3-year-mean forecasts (both beat the enhanced model).
2. Contradiction evaluation is partly circular; no contradictions are designed independently of the agents' rules.
3. Weak discrimination of ordinary errors (AUROC 60%), below simple single signals.
4. No unseen-region (leave-state-out) evaluation; no missing-value scenario evaluation.
5. Agent weights and ramp end-points are priors. Some thresholds (yield ceilings) have no citation.
6. Soil evidence is coarse: state averages of modelled values; no P, K or measured moisture.
7. Uses only 1997–2014 data and 8 crops.

---

## 12. Publication readiness

| Category | What exists | Traceable? |
|---|---|---|
| Published base-paper results | Paper PDF (uploaded earlier in the chat; **not inside the project folder**) | Yes [P] |
| Our reproduced results | `reports/STAGE1_REPRODUCTION.md`, `tables/stage1_*` | Yes, generated by code |
| Our proposed methodology | Code plus docstrings; 0th-review slides | Yes |
| Our experimentally validated results | `reports/RESULTS.md`, `tables/stage3_*`, `stage6_*` | Yes, generated by code |
| Future work | Not written up | — |
| **Manuscript** | **None in the project** (no paper draft, abstract or related-work section) | — |
| Reference list | Only scattered citations in code and config comments; no bibliography | Partly |

* **Final-year project evaluation: ready**, provided the limitations in §9 and §11 are presented honestly.
* **IEEE-style submission: not ready yet.** It needs a manuscript, the persistence baseline, a non-circular contradiction test, a region holdout, and wording that does not over-claim.

---

## 13. Project completion

| Milestone | Weight | Fraction | Weighted | Justification |
|---|---:|---:|---:|---|
| Base paper study and research gap | 5% | 0.90 | 4.50 | Paper reproduced and leakage gap shown; no written literature review |
| Dataset collection and verification | 15% | 0.75 | 11.25 | Genuine sources, checksums, fetch-rule tests. Missing: independent re-fetch, mirror URLs, any P/K/moisture data. |
| Data preprocessing and integration | 10% | 0.90 | 9.00 | Clean join, 0 missing, 0 duplicates, leakage-tested. Not area-weighted; state level only. |
| Base paper reproduction | 10% | 0.85 | 8.50 | Counts and R² reproduced; MAE off by 3.4×, unexplained |
| Enhanced ML model | 10% | 0.65 | 6.50 | Built and evaluated temporally. Does not beat naive persistence; no region holdout or CV. |
| Agronomic agents | 15% | 0.85 | 12.75 | All five implemented, tested, evidence-producing. Some thresholds uncited; soil evidence coarse. |
| Verification engine | 10% | 0.80 | 8.00 | Deterministic, calibrated, explained. REVIEW band collapsed; real-case rules (5% / 10%) not met on test. |
| Comparative evaluation and robustness | 15% | 0.55 | 8.25 | Extensive: baselines, ablations, sensitivity, noise, bootstrap. But circular contradictions, no persistence baseline, no region or missing-value scenarios, weak real-case discrimination. |
| Dashboard and website | 5% | 0.90 | 4.50 | Both UIs live on the real API. Merged build not re-tested on the PC. |
| Research paper and documentation | 5% | 0.40 | 2.00 | Strong generated docs; no manuscript |
| **Total** | 100% | | **75.25%** | |

**Weighted completion ≈ 75%.**

| Separate assessment | Estimate | Basis |
|---|---|---|
| Implementation completion | ≈ 90% | All planned components exist and run; missing: P/K data path, region holdout code |
| Experimental validation completion | ≈ 60% | Many experiments done; the most important comparisons (persistence, non-circular contradictions, region holdout) are missing |
| Research publication readiness | ≈ 35% | No manuscript; claims need rewording around §5.2 and §9 |

---

## 14. Prioritised remaining tasks

1. **Add persistence and 3-year-mean baselines** to `scripts/03_train_models.py` and RESULTS.md. Report the enhanced model's gain over them per crop, or reframe the model's role.
2. **Re-fetch NASA POWER and SoilGrids** with the existing scripts on an internet-connected machine, diff against the shipped files, and record mirror URLs and dates for the other raw files.
3. **Build a non-circular contradiction set.** Use real recorded errors (extend the 7 official-record cases with district-level anomalies), or inject errors with limits *different* from the agents' constants.
4. **Fix the decision bands.** Re-calibrate on real validation cases only, so that REVIEW exists, and report false rejection and unreliable-among-accepted at those thresholds.
5. **Add a leave-one-state-out evaluation** for the model and the verifier.
6. **Add a missing-value scenario** (drop each source in turn) and report the coverage penalty's effect.
7. **Investigate weak real-case discrimination.** Consider learning the agent weights on validation (e.g. logistic regression on agent scores) and compare with the historical-range and CQR baselines.
8. **Run the merged project on the team PC.** Run `pytest -q`, check the 3D site, commit to a fresh git repo inside `PRAMANA_PROJECT`.
9. **Fix wording.** In DISTRICT_REVIEW.md, say "automated district-level review". In the README and slides, describe pooled metrics as including synthetic cases, and drop any "more accurate than the base paper" claim.
10. **Write the manuscript:** problem, data, leakage finding, method, honest results (including where simple baselines win), limitations, and a verified reference list.

---

## 15. Commands to reproduce the experiments

Windows, from `PRAMANA_PROJECT`:

```bat
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements-lock.txt        :: exact versions that produced reports/ (Python 3.11.x)
:: if HTTPS is intercepted on your network:  pip install --use-feature=truststore -r requirements-lock.txt

python run_all.py                           :: stages 1-6, rewrites models/ and reports/ (~a few minutes)
python run_all.py --from 4                  :: only re-evaluate (needs models from stage 3)
pytest -q                                   :: 78 tests
uvicorn pramana.api.app:app --reload        :: http://127.0.0.1:8000  (3D app),  /classic  (old dashboard)

:: data re-download (needs internet; compare with data\raw before replacing)
python scripts\fetch_nasa_power.py
python scripts\fetch_soilgrids.py
CertUtil -hashfile data\raw\nasa_power\nasa_power_state_season_1995_2015.csv SHA256
```

**Audit-only check (does not modify files) for the persistence baseline in §5.2:**

```python
import numpy as np, pandas as pd
from sklearn.metrics import r2_score
d = pd.read_csv("data/processed/pramana_state_dataset.csv"); t = d[d.split == "test"]
p = np.exp(t.lag1_log); print(r2_score(t.yield_t_ha, p), np.mean(abs(p - t.yield_t_ha) / t.yield_t_ha))
```

---

## Closing questions

**What is genuinely completed?**

* Base-paper reproduction (counts and R²) and the leakage analysis.
* The integrated state-level dataset from data.gov.in APY, IMD, NASA POWER and SoilGrids.
* Three yield models with a temporal split and a calibrated 80% interval.
* Four verification agents plus the yield agent.
* The deterministic ACS engine with calibrated thresholds.
* Scenario evaluation, baselines, ablations, sensitivity, noise and bootstrap analyses.
* FastAPI service, classic dashboard and 3D web app on the real model.
* 78 tests and generated reports.

**What is partially completed?**

* Dataset verification: no independent re-fetch, no mirror URLs.
* MAE reproduction: 3.4× off.
* Verification quality on real errors: AUROC ~60%, false rejection above target.
* The REVIEW decision band.
* Soil evidence: no P, K or measured moisture.
* Testing of the merged build on the team PC.
* Documentation wording.

**What has not started?**

* Persistence-baseline comparison.
* Leave-state-out evaluation.
* Missing-value scenario evaluation.
* A non-circular contradiction benchmark.
* The research manuscript and reference list.
* Human or field validation.

**What datasets were actually used?**

* Kaggle patelris crop-yield dataset (FAOSTAT and World Bank derived), for stage 1 only.
* data.gov.in district APY crop statistics.
* IMD sub-division rainfall and district normals.
* NASA POWER monthly point data at 53 locations.
* ISRIC SoilGrids 2.0 at 53 locations.
* FAO ECOCROP.

No synthetic data stands in for observations. The test scenarios are synthetic variants of real records, by design.

**What results are scientifically verified?** These are recomputed from code and saved artefacts and are reproducible:

* the stage-1 counts and R² values;
* the leakage finding (100% twin rate);
* enhanced test R² 92.1% and MAPE 16.4%;
* the decision tables in RESULTS.md, given the saved model;
* the 7 of 7 implausible official records flagged.

"Verified" here means *reproducible from the project*. Externally, the data provenance of NASA POWER and SoilGrids is still UNVERIFIED.

**Is PRAMANA better than the base paper, and on which metrics?**

* **Not on accuracy.** The settings differ, and the base paper's 99.98% comes from a leaky split.
* On the **same** state-level temporal test, PRAMANA's model is far better than the base paper's inputs: R² 92.1% vs 70.3%, MAPE 16.4% vs 31.1%. But it is **slightly worse than a naive last-year forecast** (93.5%, 13.7%).
* PRAMANA does something the paper does not: it gives each prediction an evidence-backed decision. It reliably catches injected contradictions (99.8%, partly circular) and real implausible official records (7 of 7). It is only weakly better than chance at spotting ordinary large errors (AUROC ~60%).

**Top ten remaining tasks:** see §14.

# Data integration and leakage report (Phase 2)

* **Sources of the numbers:** `scripts/02b_integration_checks.py` → `reports/tables/p2_integration_checks.json`, `p2_imd_aggregation_sensitivity.csv`, `p2_imd_nasa_agreement_by_state.csv`, `p2_soil_point_spread.csv`.
* **Tests:** `tests/test_leakage_v2.py` (19 tests) and the existing `tests/test_data_and_leakage.py` (11 tests).

## 1. Prediction task (declared)

**PRAMANA's predictor is an end-of-season yield estimate.** It is made after the crop's season has ended, so the season's weather is known, but before the official state yield is published. Its purpose is to provide an independent expectation against which a reported or predicted yield can be checked. It is **not** a pre-season or early in-season forecast. No pre-season forecasting performance is claimed anywhere, because full-season weather is an input.

| Input | Used by | Known at prediction time? | Note |
|---|---|---|---|
| Season rainfall (IMD), season temperature, Tmax, RH, radiation, root-zone wetness (NASA POWER) for the crop's window | M4, M5, M6, agents | Yes, at season end | Full-season values |
| Rabi window Oct Y – Mar Y+1 | as above | Yes, after March Y+1 | See §3 |
| Annual (calendar-year) rainfall and annual mean temperature | M3, M4, M5 | **Only after December of year Y.** Kharif harvest is in Oct–Nov, so this is slightly later than the end of the Kharif season. | Kept for comparability with the base paper; documented |
| National pesticide use, year Y (FAOSTAT via Kaggle) | M3, M4, M5 | **No.** FAOSTAT publishes with a lag of more than a year. | Base-paper input. Kept in M3 for the reproduction; flagged as a prediction-time availability violation, though a minor one (a single national number per year). M6 does not use it. |
| Last year's official yield, 3-year mean, district expectation | M1, M2, M5, M6, Historical agent | Assumed yes. Official estimates for Y−1 are published before the end of season Y. | Earlier years only (tested) |
| Soil (SoilGrids 0–30 cm) | M4, M5, Soil agent | Yes (static) | **One static modelled value per state, not a yearly measurement** |
| Long-period-average rainfall normal 1961–2010 | Weather agent, rain_dep_pct | Yes | The IMD official LPA period. For training years before 2010 it overlaps the future, but it is a published climatological normal, not an outcome. |

## 2. Integration checks

| Check | Result |
|---|---|
| Yield recomputed as production ÷ area (tonnes ÷ hectares) | Max absolute difference **0.0** t/ha over 2,996 records |
| Duplicate state × crop × season × year keys | **0** |
| Records lost or multiplied by joins | None. 3,003 aggregated state records − 7 implausible = 2,996 in and out. Every join is many-to-one on (state, year) or (state). |
| Missing values in model inputs | **0**. History features use a documented fallback (3-year mean → training-years crop mean) with `*_missing` flags. `record_issue` is empty text when there is no issue. |
| Soil values constant over years | **True.** SoilGrids is a static map. |
| Pesticides identical across states within a year | **True.** It is a national total. |
| Names harmonised | APY crop names mapped to 8 crops (`integrate.py` `CROP_MAP`); state and season names stripped of trailing spaces; IMD sub-division spellings follow the IMD file |
| Telangana | The APY file reports Telangana **separately for 1997–2014** (9–10 districts; no Telangana record for 2012), and Andhra Pradesh has its 13 residual districts in every year. District names don't overlap. The post-2014 boundaries were applied retroactively by the publisher, so the series is consistent over time. |

## 3. Season and year alignment

* APY `Crop_Year` Y refers to agricultural year Y–Y+1.
* **Kharif** is matched to Jun–Sep of Y. **Rabi** is matched to Oct Y – Mar Y+1, with Feb–Mar Y+1 Tmax for grain filling and Dec Y – Feb Y+1 for Tmin (`nasa_power.py` l.54–55, `integrate.py` `load_imd_state`).
* Empirical check, correlation of the season-rainfall anomaly with the detrended log-yield anomaly:

| Window | n | Correlation |
|---|---:|---:|
| Kharif, Jun–Sep Y (used) | 1,446 | **+0.178** |
| Rabi, Oct Y – Mar Y+1 (used) | 726 | **+0.059** |
| Rabi, Oct Y−1 – Mar Y (shifted alternative) | 726 | −0.072 |

The used alignment is the better of the two, but the Rabi signal is weak, as expected for largely irrigated Rabi crops. The alignment is enforced by `test_rabi_rainfall_is_october_of_the_crop_year_to_march_of_the_next`.

## 4. Spatial representativeness (limitations)

* **IMD state rainfall** is the *simple* mean of the state's IMD sub-divisions. An area-weighted alternative needs a district → sub-division lookup, which is not in the project, and none was invented. A sensitivity check was run instead. For the 8 states with more than one sub-division, the Kharif departure of the individual sub-divisions differs by a **median of 7.7–30.6 percentage points**, with Maharashtra the largest. The IMD category (deficient / normal / excess) differs between a state's sub-divisions in 11–78% of years (`p2_imd_aggregation_sensitivity.csv`). State-level drought labels in these states are therefore coarse.
* **NASA POWER and SoilGrids** use 1–3 hand-chosen cropland points per state: 18 states have 1 point, 10 have 2 and 5 have 3. The points are listed in `pramana/data/sampling_points.py`, and no representativeness study was done for them. Agreement between NASA and IMD Kharif rainfall is poor in the north-eastern hill states (log correlation −0.05 in Nagaland, 0.01 in Sikkim, 0.09 in Manipur) (`p2_imd_nasa_agreement_by_state.csv`). There, NASA's coarse grid (0.5°) does not resolve the terrain. The spread of the soil points within a state is in `p2_soil_point_spread.csv`.

## 5. Leakage review

| Leakage type | Where it could occur | Finding | Test |
|---|---|---|---|
| Temporal (features) | lag, 3-year mean, district expectation | Uses years < Y only, including district area shares (`district.py` `bottom_up_from_group` l.157) | `test_history_features_use_only_earlier_years`, `test_a_records_own_yield_never_enters_its_own_features`, `test_bottom_up_expectation_uses_only_earlier_years` |
| Temporal (model / agents) | training, climatology, Historical agent history | Model and climatology use training years only; the Historical agent uses train + validation, never the test years | `test_yield_model_trained_on_training_years_only`, `test_historical_agent_never_sees_test_years`, `test_weather_climatology_comes_from_training_years` |
| Temporal (folds) | rolling-origin evaluation | train ≤ Y−3, calibration Y−2..Y−1, target Y; nothing after Y is visible | `test_three_way_folds_respect_time` (11 years), `test_fixed_benchmark_is_the_2012_three_way_fold` |
| Target | production, area or yield as features | None of the outcome columns is in any feature set | `test_no_model_uses_an_outcome_column` |
| Preprocessing | scaling, encoding, imputation | Fitted inside the sklearn pipeline on training rows; the history fallback mean uses training rows only | `test_scalers_are_fitted_on_training_rows_only` |
| Calibration | conformal offset, decision thresholds | The conformal offset uses calibration years only. **v1 thresholds were calibrated on validation cases pooled with synthetic contradictions.** v2 recalibrates on real out-of-fold cases (Phase 5). | `test_conformal_offset_uses_only_the_calibration_years` |
| Geographic | leave-one-state-out | Implemented in Phase 7, with its own test | `tests/test_robustness_v2.py` |
| Benchmark reuse | v1 design decisions saw 2012–14 results | **Not leakage of data, but of decisions.** 2012–14 is treated as a previously-seen benchmark. All v2 tuning uses rolling-origin years 2004–2011 (`pramana/evaluation/temporal.py`). | `test_tuning_years_never_include_benchmark_years` |

## 6. Evaluation design adopted for v2

| Design | Definition | Purpose |
|---|---|---|
| Fixed benchmark (v1, unchanged) | train 1997–2009, calibration 2010–11, test 2012–14 | Comparability with v1. **Previously seen**, so it is not an untouched final test. |
| Rolling origin, three-way | target year Y: train ≤ Y−3, calibration Y−2..Y−1 | Out-of-fold predictions and agent results for **Y = 2004–2011**. These are used for all v2 tuning (model choice, fusion weights, thresholds). |
| Expanding window | target year Y: train ≤ Y−1 | Point-forecast comparison across years (Phase 3, Phase 7) |
| Leave-one-state-out | model trained without the state; with and without the state's own yield history | Geographic generalisation (Phase 7) |
| Untouched later period | 2015+ | Only if compatible post-2014 data exist (Phase 1 search). Otherwise disclosed as unavailable. |

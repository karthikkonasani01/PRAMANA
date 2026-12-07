# Final model benchmarks (v2.2, Task 2)

## Sources and protocol

**Sources**
* `scripts/20_v22_predictors.py` → `reports/tables/v22/predictor_*.csv`
* `scripts/26_v22_final_test.py` → `reports/tables/v22_final/prediction_*.csv`
* Figure: `reports/figures/v22/prediction_error.png`

**Development**
* Nested rolling origin, target years 2004–2017, 2,485 records.
* For year Y: train on years ≤ Y−3; choose hyper-parameters and ensemble weights on Y−2..Y−1; predict Y.
* Uses verified inputs only, except the two rows marked "unverified", which exist only to measure those inputs.

**Final test**
* 2018–2022, 1,020 records. The predictor was frozen at 23:00 UTC on 2026-12-01, before any 2018+ yield was read (`FREEZE_v22.json`).
* Paired bootstrap clustered by state-year, 2,000 resamples.

## 1. Development comparison (2004–2017)

| Model | MALE | MAPE % | R² % | RMSE t/ha | APE > 30% |
|---|---:|---:|---:|---:|---:|
| M1 last year's yield (persistence) | 0.1599 | 16.56 | 91.70 | 1.616 | 15.2% |
| M2 3-year mean | 0.1588 | 16.36 | 92.33 | 1.553 | 13.3% |
| M2t robust trend | 0.1648 | 17.39 | 91.70 | 1.615 | 15.7% |
| M6 v2.1 configuration, all v2.1 inputs (benchmark) | 0.1534 | 16.21 | 92.38 | 1.548 | 13.2% |
| M6 v2.1 configuration, verified inputs | 0.1548 | 16.22 | 92.40 | 1.546 | 13.3% |
| **M6-H: history dynamics only (selected)** | **0.1529** | 16.25 | 92.26 | 1.560 | 13.4% |
| M6 + IMD rainfall | 0.1534 | 16.24 | 92.36 | 1.551 | 13.6% |
| M6 + rainfall + agronomic rain response | 0.1531 | 16.21 | 92.33 | 1.554 | 13.4% |
| M6 + … + crop-specific rain sensitivity | 0.1537 | 16.26 | 92.20 | 1.566 | 13.4% |
| M6 + … + trend gap (lowest MALE) | 0.1526 | 16.18 | 92.32 | 1.554 | 13.5% |
| M6 + NASA POWER anomalies (unverified) | 0.1529 | 16.31 | 92.26 | 1.560 | 13.1% |
| M6 + SoilGrids soil (unverified) | 0.1537 | 16.27 | 92.32 | 1.554 | 13.6% |
| Validation-selected ensemble {M1, M2, M2t, best M6} | 0.1527 | 16.06 | 92.34 | 1.552 | 14.0% |

MALE = mean |log(prediction / official yield)|.

### Feature-group benefit

Each row adds one group to the model in the row before; negative = better.

| Group added | ΔMALE | 95% CI | Measurable? |
|---|---:|---|---|
| History dynamics (momentum, district gap, volatility) over the 3-year mean | −0.0059 | −0.0083 to −0.0034 | **Yes** |
| IMD rainfall + missing flag | +0.0005 | −0.0006 to 0.0017 | No |
| Agronomic rain response (asymmetric drought and surplus, rain-dependence) | −0.0003 | −0.0012 to 0.0005 | No |
| Crop-specific rain sensitivity | +0.0006 | 0.0000 to 0.0012 | No (slightly worse) |
| Trend gap | −0.0005 | −0.0010 to −0.0002 | Statistically yes; practically negligible (0.3% of MALE) |
| NASA POWER anomalies | −0.0006 | −0.0022 to 0.0011 | No |
| SoilGrids soil | +0.0003 | −0.0001 to 0.0007 | No |

### Selection rule

Fixed before the comparison: retain the simplest model unless a more complex one is measurably better.

* **M6-H was selected.** Against persistence it gives ΔMALE −0.0069 (CI −0.0136 to −0.0005).
* **The best variant was not adopted.** It differs from M6-H by 0.0003, and the ensemble is no better.
* **Hyper-parameters:** alpha = 1000 and shrink = 1, the modal nested choice (7 of 14 folds).
* **Weather out of the predictor.** M6-H uses no weather. Rainfall is still used as evidence by the Weather agent.

### Robustness

* **By period.** M6-H beats persistence in 2004–2011 (0.1539 vs 0.1640). In 2012–2017 the margin is small (0.1517 vs 0.1543).
* **By crop.** M6-H is better than persistence for Maize, Potato, Rice, Sorghum and Wheat. It is worse for Cassava (0.150 vs 0.132), Sweet potato (0.150 vs 0.132) and Soybean (0.241 vs 0.232).

## 2. Final untouched test 2018–2022 (1,020 records, 32 states)

| Model | MALE | MAPE % | MdAPE % | R² % | MAE t/ha | RMSE t/ha | APE > 30% |
|---|---:|---:|---:|---:|---:|---:|---:|
| **M6-H (v2.2, frozen)** | **0.1077** | **11.28** | 6.01 | **96.59** | **0.509** | **1.188** | **7.4%** |
| M6 v2.1 (frozen 2026-12-02) | 0.1125 | 11.55 | 6.33 | 96.38 | 0.532 | 1.223 | 7.8% |
| M2 3-year mean | 0.1156 | 11.70 | 6.51 | 96.11 | 0.544 | 1.269 | 8.6% |
| M1 persistence | 0.1170 | 11.88 | 6.13 | 95.87 | 0.536 | 1.308 | 9.4% |

| Paired comparison (state-year cluster bootstrap) | ΔMALE | 95% CI | Result |
|---|---:|---|---|
| M6-H − M1 persistence | −0.0093 | −0.0173 to −0.0020 | **Significant** |
| M6-H − M2 3-year mean | −0.0079 | −0.0119 to −0.0043 | **Significant** |
| M6-H − M6 v2.1 | −0.0048 | −0.0068 to −0.0029 | **Significant** |

**Results by year and crop**
* **Every year:** M6-H beats persistence each year (2018 0.115 vs 0.120 … 2022 0.102 vs 0.110).
* **By crop:** it is better for 7 of 8 crops. The exception is Sweet potato (0.096 vs 0.090, 36 records).

## 3. Relation to the v2.1 benchmark

* **v2.1 numbers are not directly comparable to v2.2's.** v2.1's figures on 2015–2017 (R² 93.78%, MAE 0.681 t/ha, RMSE 1.450, MAPE 18.18%) come from different years.
* **The fair comparison is the table above:** both frozen predictors on the same untouched 2018–2022 records. **There M6-H is better than v2.1 on every metric.**
* **The level of 2018–22 errors is lower than in 2015–17** for every model, persistence included (MAPE 11.9% vs 18.4% in 2015–17). The later years were easier to forecast; the 2015 drought year is the main reason.

## 4. Conclusion

* **The gain is real but small.** Machine learning beats carrying the official history forward by about 0.009 in log error (≈0.9 percentage points of MAPE).
* **Where the gain comes from:** all of it comes from history dynamics.
* **What did not help:** weather, soil and agronomic interactions gave no measurable improvement in these state-level data.
* **The simplest defensible model was retained.**

# Final prediction-interval calibration (v2.2, Task 3)

## The problem and the protocol

**The problem.** v2.1's nominal 80% interval covered only **70.16%** of the 2015–2017 records. It used conformalised quantile gradient boosting, calibrated on two years.

**Sources**
* `scripts/21_v22_intervals.py` → `reports/tables/v22/interval_*.csv`
* `reports/tables/v22_final/interval_coverage.csv`
* Figure: `reports/figures/v22/interval_coverage.png`

**Protocol.** Development used target years 2008–2017 (1,753 records).
* **Genuine forecast errors only:** every variant calibrates year Y using out-of-fold forecast errors of earlier years, each from a model trained ≥ 3 years before.
* **No refitting on the calibration years.**
* **Rule fixed before the results:** among variants with overall coverage ≥ 78% and every crop ≥ 70%, choose the lowest mean interval score; on a tie, the simpler variant.

## 1. Development comparison (2008–2017)

| Variant | Coverage | Median width (× prediction) | Interval score | Worst crop | Worst year | < 3 earlier records | Never-reported combination |
|---|---:|---:|---:|---:|---:|---:|---:|
| G2: global, previous 2 years (v2.1 sample size) | 81.5% | 0.444 | 0.921 | 59.7% | 68.8% | 67.0% | 33.3% |
| G5: global, previous 5 years | 80.9% | 0.463 | 0.917 | 59.7% | 68.8% | 65.6% | 34.6% |
| GA: global, all previous years | 81.3% | 0.482 | 0.916 | 60.5% | 70.2% | 65.6% | 33.3% |
| **N5: normalised by own volatility, previous 5 years (selected)** | **81.2%** | **0.362** | 0.946 | **73.8%** | 68.8% | 65.6% | 29.5% |
| NC5: normalised + by crop | 81.6% | 0.390 | 0.991 | 75.4% | 71.2% | 67.0% | 29.5% |
| NH5: normalised + by history class | 81.6% | 0.383 | 1.089 | 76.8% | 73.5% | 85.9% | 64.1% |
| NHC5: normalised + crop × history class | 82.4% | 0.408 | 1.547 | 76.8% | 73.8% | 85.9% | 64.1% |
| ACI: adaptive conformal on N5 | 80.9% | 0.370 | 0.963 | 73.7% | 66.3% | 65.9% | 29.5% |

**What N5 is**
* Interval = prediction × exp(± q·σᵢ).
* σᵢ = max(standard deviation of the record's last ≤ 5 log yields, 0.05).
* q = the conformal 80% quantile of |log error|/σ over the previous five years' forecast errors.

**Why it was selected**
* It meets the coverage rule with the narrowest median interval.
* Global intervals are 28% wider and still fail one crop: Soybean, 59.7%.

## 2. Effects investigated

| Effect | Finding |
|---|---|
| **Residual change over time** | The 80th percentile of \|log error\| ranges from 0.18 (2013) to **0.34 (2015, a drought year)**. A year-wide shock makes errors move together, which breaks the exchangeability that conformal coverage assumes. Every variant fell below 79% in 2015. This is disclosed rather than tuned away. |
| **Crop-specific calibration (NC5)** | Raises the worst crop to 75.4% but makes intervals wider, with a worse interval score. Not selected. |
| **Group-conditional calibration (NH5, NHC5)** | Fixes the < 3-records group (85.9%) at a much higher interval score, so it is not selected. Instead those cases are marked **"interval not calibrated"** and can never be ACCEPTed. |
| **Adaptive calibration (ACI)** | Yearly feedback over-reacts with only 10 yearly steps: worst year 66.3%. No gain. |
| **Missing weather** | M6-H uses no weather, so missing rainfall does not change the interval. N5 coverage was 80.6% with rainfall observed (1,694 records) and 96.6% with rainfall missing (59 Rabi-2017 records). In 2018–2022, rainfall is missing for every record and coverage is 86.1%. |
| **Unseen states / never-reported combinations** | Coverage 30–35% for every variant without history-class calibration. The interval for such cases is shown with a warning, and the engine abstains (REVIEW). |
| **Small samples** | Per-crop pools in a 5-year window contain 30–300 errors. Groups under 40 fall back to the next level. With so few points, a crop's coverage can shift by ±8 points by chance. |

## 3. Final untouched test 2018–2022 (interval frozen: q = 1.779, pool 2013–2017)

| Group | n | Coverage | Median width |
|---|---:|---:|---:|
| **All records** | 1,020 | **86.1%** | 0.335 |
| 3+ earlier records ("calibrated") | 971 | 87.2% | 0.334 |
| < 3 earlier records ("not calibrated", warned) | 49 | 63.3% | 0.459 |
| 2018 / 2019 / 2020 / 2021 / 2022 | 209 / 211 / 205 / 198 / 197 | 88.5 / 85.8 / 84.9 / 83.8 / 87.3% | 0.38 / 0.41 / 0.35 / 0.30 / 0.31 |
| Worst crop (Soybean, 88 records) | 88 | 81.8% | 0.699 |
| **v2.1 interval (CQR, frozen), same records** | 1,020 | **73.9%** | 0.252 |

**Coverage results**
* **Under-coverage is repaired.** Coverage rose from 73.9% (v2.1) to 86.1% (v2.2) on identical untouched records, and every crop and year is ≥ 81.8%.
* **The interval is slightly conservative here.** 2018–2022 errors were smaller than the 2013–2017 errors it was calibrated on (2015 drought), so it is 6 points over nominal.

**Width**
* The median width is 33.5% of the prediction, against 25.2% for v2.1.
* The extra width is what an honest 80% interval costs on these data. It is not achieved by inflating every interval: the normalised interval is narrow for stable series (Rice 0.23, Cassava 0.18) and wide for volatile ones (Soybean 0.70, Sorghum 0.61).

# Final dataset verification (final validation cycle, 2026-12-05)

This version supersedes the v2.2 document. The v2.2 text is in git history at tag `v2.3-release`.

**Evidence**
* `FINAL_DATASET_MANIFEST.csv` (v2.3 release)
* `reports/tables/final/provenance_recheck.json`
* `data/external/imd_gridded/SOURCE.md`
* `data/external/upag/SOURCE.md`
* `reports/PROVENANCE_MIRROR_CHECKS.csv`
* `data/external/EXTRACT_INFO.json`

**How acquisition ran in this cycle.** The workspace shell cannot reach government or NASA hosts (the proxy refuses them). Every attempt below therefore ran in the built-in browser on the user's computer, against the official sites. Large raw files were reduced in the browser. Every table that came back was checked against a SHA-256 computed in the browser before transfer. No mirror, cache or hand-copied value was used.

## 1. Status of every dataset

| Dataset | Role in the frozen system | Verification | Status | Licence / terms |
|---|---|---|---|---|
| DES district APY 1997–2014 (data.gov.in copy) | Yields, history | Byte-identical to 3 public copies; agrees with the IDP/DES series | **VERIFIED** | GODL-India |
| India Data Portal APY extract (DES), pinned commit | 2015–2017 development; 2018–2022 test | Pinned SHA-256; units asserted | **VERIFIED** | ODC-By |
| IMD sub-divisional rainfall 1901–2017 | Weather agent (to 2017) | Byte-identical to public copies | **VERIFIED** | GODL-India |
| **IMD gridded rainfall 0.25° and Tmax 1°, 1997–2024** | **Experiments only** (E1/E2, shock analysis); not in the frozen system | 56 official yearly files; byte counts and SHA-256 recorded (`imd_source_files_sha256.csv`); 28/28 reduced year lines hash-verified; agreement with the sub-divisional series (below) | **ACQUIRED AND VERIFIED** (new) | IMD research download with requested citation (Pai et al. 2014); raw files not redistributed |
| **UPAg state yields 2018-19 to 2024-25** (5 crops, major states) | **Independent evaluation only** | Official MoA&FW portal (DA&FW source); hash-verified transfer; 66 of 179 series match the DES panel on 2018–2022 (median \|log ratio\| 0.0003) | **ACQUIRED AND VERIFIED** (new) | Public government dashboard; no open licence stated, so cite and do not redistribute in bulk |
| NASA POWER monthly point data | Excluded from the frozen system | Rebuilt from the live official API v2.10.1 (the recorded version): 13,858 / 13,860 values identical; 2 differ by 0.01 at a rounding boundary | **VERIFIED** (was UNVERIFIED) | No restrictions; citation requested |
| ISRIC SoilGrids 2.0 point values | Excluded from the frozen system | Rebuilt from the live REST API at the 53 recorded locations: **byte-identical** (SHA-256 bae38ae8…) | **VERIFIED** (was UNVERIFIED and FLAGGED). The REST service was live on 2026-12-05, so the recorded download is reproducible. | CC BY 4.0 |
| DataMeet India state boundaries | Experiments (cell → state) | SHA-256 efef67f6…; cell map reproducible byte for byte | Used with attribution; not official Survey of India boundaries | CC BY 4.0 |
| FAO ECOCROP (OpenCLIM copy) | Crop Requirement ranges | Byte-identical to repository | Copy VERIFIED; **licence UNVERIFIED** | Do not redistribute |
| Kaggle "Crop Yield Prediction Dataset" | Base-paper reproduction only | Byte-identical to 4 public copies | Integrity VERIFIED; **licence UNVERIFIED** | Do not redistribute |
| Soil Health Card N/P/K | Not used | Only 2023–25; no time overlap | Not used; nothing imputed | ODC-By |

**NASA POWER and SoilGrids stay excluded** even though their provenance is now resolved:
* re-introducing them would change the frozen predictor and agents;
* development evidence showed no measurable benefit (Δ mean |log error| −0.0006 and +0.0003, CIs including 0).

## 2. IMD gridded data: processing and validity

**Grids**
* Rainfall: 135 × 129 cells, 6.5–38.5 °N, 66.5–100 °E, mm per day, −999 missing.
* Tmax: 31 × 31 cells, 7.5–37.5 °N, 67.5–97.5 °E, °C, 99.9 missing.
* Both are little-endian float32 with longitude varying fastest. The layout was confirmed: 294 of 316 land cells are valid on day 1 in this orientation, against 143 in the transposed one.

**Aggregation:** mean over each state's cells (cell centre inside the DataMeet polygon). The Andaman & Nicobar Islands have no valid rainfall cells, so their rainfall is missing.

**Features**
* Seasonal totals; the longest June–September run of days below 2.5 mm; rainy days (≥ 2.5 mm).
* Mean Tmax for June–September and February–March.
* Heat days: ≥ 35 °C in June–September, ≥ 34 °C in February–March, ≥ 40 °C in March–May.
* Departures and anomalies against 1997–2017 crop-year normals. Normals use crop years ≤ 2017 only (test `test_imd_normals_use_development_years_only`).

**Crop calendar**
* KH = June–September of year Y.
* RB = October–December of Y plus January–March of Y+1 (test `test_rabi_window_uses_next_years_january_to_march`).
* SM = April–May (approximation).
* AN = calendar year.

**Availability:** the values are known only after the season ends. They are suitable for post-season verification and are never used by the predictor.

**Agreement with the sub-divisional series, 1997–2017** (`imd_vs_subdivision.csv`):

| Window | Median within-state r | Median ratio (gridded / sub-divisional) |
|---|---|---|
| June–September | 0.87 | 0.99 |
| October–March | 0.96 | 1.06 |
| Whole year | 0.95 | 0.99 |
| Summer | 0.77 | 0.82 (March excluded) |

## 3. Unseen yield records (2023 onward)

* **DES APY report portal (`data.desagri.gov.in/website/crops-apy-report-web`):** did not load, even after site access was granted in the browser. **BLOCKED.**
* **UPAg Open API (`data.upag.gov.in`):** requires a registered account (username and password). Creating or using an account is the user's decision, so it was not used.
* **UPAg "APY Major States" public dashboard:** state yields by season for rice, wheat, maize, jowar and soybean, 2018-19 to 2024-25.
  * Of 179 panel series for these crops, 110 overlap with UPAg and 66 meet the compatibility rule (≥ 3 overlapping years, median |log ratio| ≤ 0.05, maximum ≤ 0.15).
  * Autumn and Winter rice have no UPAg counterpart.
  * Potato, cassava and sweet potato are absent.
  * Result: **132 genuinely unseen records** (66 × 2023-24, 66 × 2024-25), evaluated once after pre-registration (`docs/final/FINAL_VALIDATION_REPORT.md` §4.3).
* **Cross-source discrepancies:** 34 of 462 overlapping 2018–2022 records differ by more than 15% between DES and UPAg (`official_source_discrepancies.csv`). They are kept as a documented data limitation; neither source was "corrected".

## 4. Manual acquisition instructions (for what remains blocked)

| Item | Official link | What to get | Destination |
|---|---|---|---|
| DES APY 2023-24 onward, all crops and states, district level | https://data.desagri.gov.in/website/crops-apy-report-web | Report "Crop Production Statistics", years 2023-24 and 2024-25, all states, crops Rice, Wheat, Maize, Jowar, Soyabean, Potato, Tapioca, Sweet Potato, all seasons, district-wise; export CSV/XLSX | `data/external/raw/des_apy_2023_2025/` (record the SHA-256 in `EXTRACT_INFO.json`) |
| UPAg Open API (state and district) | https://data.upag.gov.in/redoc | Register an account; source `dafw_district` / `dafw_state` | Same folder |
| Kaggle licence | https://www.kaggle.com/datasets/patelris/crop-yield-prediction-dataset | Screenshot or save the licence field | `data/verification/licences/` |
| ECOCROP terms | FAO ECOCROP / OpenCLIM repository page | Save the terms page | `data/verification/licences/` |

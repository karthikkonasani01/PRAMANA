# Dataset provenance report (Phase 1)

* **Checked:** 2026-12-01, from the cloud build environment.
* **Machine-readable versions:**
  * `reports/DATASET_MANIFEST.csv`: checksums, shapes, missing cells, duplicates, coverage
  * `reports/DATA_DICTIONARY.csv`: every column of the integrated dataset, with unit, source and nature
  * `reports/PROVENANCE_MIRROR_CHECKS.csv`: every public copy compared
* **Rules:** nothing in this report is filled in from memory. Anything that could not be read at its source is marked **UNVERIFIED**, with the exact error.

## Access from the build environment

* `curl` to data.gov.in, fao.org, gaez.fao.org, power.larc.nasa.gov, rest.isric.org, soilhealth.dac.gov.in, kaggle.com, indiadataportal.com and data.desagri.gov.in all failed with `curl: (56) CONNECT tunnel failed, response 403`.
* `raw.githubusercontent.com` and `git` over HTTPS worked.
* WebFetch could read some publisher pages. Kaggle pages returned only meta tags, and the data.gov.in licence page returned `ROBOTS_UNREACHABLE`.

## 1. Datasets

| # | Dataset (official title) | Publisher | Local file(s) | Original URL / endpoint | Public copy matched | Licence | Nature of values |
|---|---|---|---|---|---|---|---|
| 1 | Crop Yield Prediction Dataset (Kaggle, patelris) | Kaggle user patelris; components from FAOSTAT and World Bank | `data/raw/base_kaggle/*.csv` | https://www.kaggle.com/datasets/patelris/crop-yield-prediction-dataset | **Exact SHA-256**, all 5 files: `raw.githubusercontent.com/gnatnib/crop_yield_prediction/8477c251e44f220a96e4b621f9a768b5c9789b60/` | Kaggle licence UNVERIFIED (page unreadable); FAOSTAT component CC BY 4.0 (confirmed, fao.org terms) | Derived compilation of national reported statistics and country climate aggregates |
| 2 | District-wise, season-wise crop production statistics (APY) | Directorate of Economics & Statistics, MoA&FW (per SOURCES.md and the IDP copy of the same series) | `data/raw/district_apy/crop_production_district.csv` | https://www.data.gov.in/catalog/district-wise-season-wise-crop-production-statistics-0 (title confirmed; resource list and licence field empty when read) | **Exact SHA-256**: ritveek19/EDA_CropProduction @ 072b0d2456abc456fcf23db555ee0813b81c165e; renukadhule/Crop_Production_Python_Analysis; IamuserATUL/AgriBuisness-EDA | GODL-India claimed, UNVERIFIED (`ROBOTS_UNREACHABLE`) | Reported official statistics (district) |
| 3 | Sub-divisional monthly rainfall 1901–2015; district rainfall normals | India Meteorological Department via data.gov.in | `data/raw/imd_rainfall/*.csv` | https://data.gov.in/resource/sub-divisional-monthly-rainfall-1901-2017 ; https://www.data.gov.in/resource/district-rainfall-normal-mm-monthly-seasonal-and-annual-data-period-1951-2000 | **Exact SHA-256**: Osprey-DS/Rainfall-Measurement-in-INDIA-in-the-time-of-1901-to-2015 (master); Subhankar29/Block-chain-based-smart-farmer-Insurance (master) | UNVERIFIED (no licence field on the pages) | Gauge observations, area-averaged by IMD; normals are 1951–2000 climatology |
| 4 | FAO ECOCROP | FAO Land and Water Division; redistributed by OpenCLIM (UKCEH) | `data/raw/ecocrop/EcoCrop_DB.csv` | https://gaez.fao.org/pages/ecocrop ; https://github.com/OpenCLIM/ecocrop | **Exact SHA-256**: OpenCLIM/ecocrop main @ f13577f4237604b15d85d8e43741714a2d1eb2d4 | OpenCLIM copy OGL v3.0 (confirmed); FAO licence not stated on the page | Expert-compiled database |
| 5 | NASA POWER monthly point data (community AG) | NASA Langley Research Center, POWER project | `data/raw/nasa_power/nasa_power_state_season_1995_2015.csv` (derived: 53 points → 33 states × 1995–2015) | `https://power.larc.nasa.gov/api/temporal/monthly/point?parameters=T2M,T2M_MAX,T2M_MIN,RH2M,PRECTOTCORR,ALLSKY_SFC_SW_DWN,GWETROOT&community=AG&longitude={lon}&latitude={lat}&start=1995&end=2016&format=JSON` (path confirmed in NASA docs) | None exists | No explicit licence; acknowledgement required (text in SOURCES.md) | MERRA-2 reanalysis and CERES / GEWEX satellite estimates; **not station observations** |
| 6 | ISRIC SoilGrids 2.0 (250 m), 0–30 cm | ISRIC – World Soil Information | `data/raw/soilgrids/soilgrids_points_0_30cm.csv` (derived: 53 points) | `https://rest.isric.org/soilgrids/v2.0/properties/query?...&property=phh2o&property=soc&property=nitrogen&property=clay&property=sand&property=cec&depth=0-5cm&depth=5-15cm&depth=15-30cm&value=mean` | None exists | CC BY 4.0 (confirmed) | **Machine-learning modelled soil map, not measurements**; static; `nitrogen` is TOTAL N (g/kg), not plant-available N |
| 7 | India Data Portal "Crop Wise Area Production Yield" (APY 1997–2022) — v2 untouched test only | Source: DES, MoA&FW (confirmed on the IDP page) | `data/external/idp_apy_8crops_1997_2017.csv` (extract; raw copy gitignored) | https://ckandev.indiadataportal.com/dataset/area-production-yield-apy/resource/f980409d-49a2-42ae-9eb0-182365005c04 | github.com/Suryansh2301/crop-prediction @ e72233978f8d825b03ae7a18f0dce2ac74ab9939 (SHA-256 in `data/external/EXTRACT_INFO.json`) | Open Data Commons Attribution (confirmed) | Reported official statistics (district) |
| 8 | IMD sub-divisional monthly rainfall 1901–2017 — v2 untouched test only | IMD via data.gov.in | `data/external/raw/Sub_Division_IMD_2017.csv` | as row 3 | omkarsgit/Agriculture-project @ 5f4a68c88eb6fe96ca5febd03019d7f7825a89d8 (SHA-256 af19f8cc…) | as row 3 | Gauge observations; value-identical to row 3 for 1901–2015 |

**Recommended citations** (only parts confirmed at the source):
* **SoilGrids:** Poggio, L., de Sousa, L. M., Batjes, N. H., Heuvelink, G. B. M., Kempen, B., Ribeiro, E., Rossiter, D. (2021). SoilGrids 2.0: producing soil information for the globe with quantified spatial uncertainty. *SOIL* 7, 217–240. doi:10.5194/soil-7-217-2021.
* **OpenCLIM ECOCROP copy:** DOI 10.5281/zenodo.10843625.
* **NASA POWER:** the acknowledgement sentence in `data/raw/SOURCES.md`.
* **Others:** cite the titles and URLs above. Full BibTeX: `reports/VERIFIED_REFERENCES.bib`.

## 2. File facts

Generated in `reports/DATASET_MANIFEST.csv`, which covers rows, columns, missing cells, duplicates, years, regions and crops for every file.

| File | Notes |
|---|---|
| Kaggle files | 1990–2013, 101 countries, 10 crops; India 4,048 rows and 8 crops. Yield in hg/ha. Rainfall for India is a constant 1,083 mm. |
| District APY | 1997–2015, but 2015 is partial (Odisha and Sikkim only), so the project uses 1997–2014. Area in ha, production in t for the 8 PRAMANA crops. Season strings are space-padded. |
| IMD | 36 sub-divisions × 1901–2015. 26 annual totals are missing (a missing month). Two state-years used by PRAMANA are affected (Karnataka 2012, Madhya Pradesh 2000) and flagged `rain_annual_partial` in v2. |
| NASA POWER | 693 rows, no missing values. |
| SoilGrids | 53 points, no missing values. |
| Integrated dataset | 2,996 records × 44 columns (v2 adds `trend_log`, `sd_log`, `rain_annual_partial`); 0 duplicate keys. History-feature fallbacks are flagged. |

## 3. Acquisition dates

* The only record is `data/raw/SOURCES.md`: "downloaded November 2026" for NASA POWER and SoilGrids, and no date for the Kaggle and data.gov.in mirror copies.
* No request logs or cached API answers exist in the project (`cache/` folders absent).
* Acquisition dates are therefore **UNVERIFIED**. File modification times only show when files were copied.

## 4. Newer data (beyond 2014)

* A genuine, compatible source exists: the India Data Portal APY extract (DES), 1997–2022.
* On the 1997–2014 overlap it matches the project's district file:
  * 99.2% of state yields within 1%;
  * 98.6% of state areas within 1%;
  * spot keys (Punjab wheat Rabi 2010, UP rice Kharif 2012) exactly.
* IMD rainfall is available to 2017.
* **NASA POWER cannot be fetched here.** The untouched test therefore covers 2015–2017, with NASA inputs present only for crop year 2015, and Rabi 2017 is excluded (it needs 2018 rainfall). Results: `reports/INDEPENDENT_VALIDATION_REPORT.md` §5.

## 5. Soil phosphorus, potassium, available nitrogen and measured moisture

* **Soil Health Card data with available N, P and K exist.** The India Data Portal "Soil Nutrient Analysis" (ODC-By) is village level, but covers 2023–2025 only and is 1.2 GiB. State-level files on dataful.in have no named licence. **None was reachable from the build environment**, and none overlaps the 1997–2015 training years. None contains measured soil moisture.
* **They were not integrated, and no synthetic soil values were generated.**
* **What the project keeps instead:**
  * SoilGrids total N, labelled as total N, not available N;
  * NASA GWETROOT, labelled as modelled root-zone wetness, not measured moisture;
  * optional user-entered soil-test values (available N / P / K in kg/ha, pH, moisture), which the Soil agent treats as field tests with full confidence.

# Raw data sources

Every file in `data/raw/` is used exactly as downloaded. All cleaning, joining and aggregation happens in code
(`pramana/data/`), so the full pipeline can be re-run from these files. Use the SHA-256 checksums to confirm
that a copy you download yourself is identical:

```
sha256sum data/raw/*/*.csv            # Linux / macOS
CertUtil -hashfile <file> SHA256      # Windows
```

> **Not included in this public repository:** `base_kaggle/` and `ecocrop/`. Their redistribution licences could not be verified, so they were removed from the whole history before publication. Download them from the links below into `data/raw/base_kaggle/` and `data/raw/ecocrop/` and check them against the SHA-256 hashes listed at the end of this file. The base-paper reproduction and the Crop Requirement agent need them in place.

| File | Rows | What it is | Original source |
|---|---:|---|---|
| `base_kaggle/yield_df.csv` | 28,242 | The base paper's dataset: country, crop, year, yield (hg/ha), rainfall, pesticides, temperature | Kaggle, *Crop Yield Prediction Dataset* (patelris), built from FAOSTAT and World Bank data — https://www.kaggle.com/datasets/patelris/crop-yield-prediction-dataset |
| `base_kaggle/pesticides.csv`, `rainfall.csv`, `temp.csv`, `yield.csv` | 4,349 / 6,727 / 71,311 / 56,717 | The component tables of the same Kaggle dataset | same as above |
| `district_apy/crop_production_district.csv` | 246,091 | District × crop × season × year area (ha) and production (t), 1997–2015 | Directorate of Economics & Statistics, Ministry of Agriculture, via data.gov.in, *District-wise, season-wise crop production statistics* — https://www.data.gov.in/catalog/district-wise-season-wise-crop-production-statistics-0 (same file as Kaggle *Crop Production in India*, abhinand05) |
| `imd_rainfall/subdiv_rainfall_1901_2015.csv` | 4,116 | Monthly rainfall (mm) of the 36 IMD meteorological sub-divisions, 1901–2015 | India Meteorological Department via data.gov.in, *Sub Divisional Monthly Rainfall* — https://data.gov.in/resource/sub-divisional-monthly-rainfall-1901-2017 (1901–2015 version as in Kaggle *Rainfall in India*, rajanand) |
| `imd_rainfall/district_rainfall_normal.csv` | 641 | District rainfall normals (mm) | same Kaggle / data.gov.in release |
| `ecocrop/EcoCrop_DB.csv` | 2,568 | FAO ECOCROP crop requirements (temperature, rainfall, pH ranges, killing temperature) | FAO ECOCROP — https://www.fao.org/land-water/resources/tools/databases/ecocrop/en ; CSV from https://github.com/OpenCLIM/ecocrop |
| `nasa_power/nasa_power_state_season_1995_2015.csv` | 693 | Season weather per state and year (33 states × 1995–2015) | NASA POWER monthly point API, community AG, API v2.10.1, downloaded November 2026 — https://power.larc.nasa.gov . Rebuild with `python scripts/fetch_nasa_power.py` |
| `soilgrids/soilgrids_points_0_30cm.csv` | 53 | Topsoil (0–30 cm) pH, organic carbon, total N, clay, sand, CEC at 53 locations | ISRIC SoilGrids 2.0 REST API, downloaded November 2026 — https://rest.isric.org/soilgrids/v2.0/ . Rebuild with `python scripts/fetch_soilgrids.py` |

The CSV copies of the Kaggle and data.gov.in files were taken from public mirrors of those releases; the
checksums below identify the exact versions used.

## Checksums (SHA-256)

```
3d47d3fdc35950b5333348c0d28dbe5534346237813dd1db9d4c26f2935d888b  base_kaggle/yield_df.csv
913fa4d98285a18eb4893210340c585010d2756019d2c6a0120ec86b39e21fca  base_kaggle/pesticides.csv
684df19bb1bdc27f389643758ad852f0cc247cb982bebf9cf4c0fb1e3797e4c4  base_kaggle/rainfall.csv
0635487775a8948dc6f8035750690dc1f6f988b7f2c15e113866e2c84df158ae  base_kaggle/temp.csv
ddd4855e82cc072433555c972fef6728a05b28f17651221aeb5aac9136ec358c  base_kaggle/yield.csv
5b2637058ca4aff2ef7c0e0f2f391bca712300d082693b585f489871fd91d520  district_apy/crop_production_district.csv
4e48318212980786c60a727b1b69f07d6844391040ea376e6a7ed8de5933b484  imd_rainfall/district_rainfall_normal.csv
635c98a69f07e6ab028414d2411a1e3b4c9ac4b7a5ee4748701a32297d939de7  imd_rainfall/subdiv_rainfall_1901_2015.csv
4187e8846336e185c4583165211c5981855e95adfbefd897bd2bd481de48d106  ecocrop/EcoCrop_DB.csv
e60e5f498f4bd2c14feea64bff47d231c0e506a86013009fa70fc215b686eef5  nasa_power/nasa_power_state_season_1995_2015.csv
bae38ae8ffd2653ad2a10db06d6fe11c43b6a5cd52ecb25353c17e47fc383efe  soilgrids/soilgrids_points_0_30cm.csv
```

## NASA POWER and SoilGrids: how the two derived raw files were made

Both come from the same 53 locations (`pramana/data/sampling_points.py`, one to three agricultural locations per
state). The rules below are implemented in `pramana/data/nasa_power.py` and `pramana/data/soilgrids.py`, and
`tests/test_fetch_definitions.py` checks, from saved API answers, that they rebuild the shipped rows byte for byte.

**NASA POWER** (monthly T2M, T2M_MAX, T2M_MIN, RH2M, PRECTOTCORR, ALLSKY_SFC_SW_DWN, GWETROOT), for crop year Y:

| Window | Months | Variables |
|---|---|---|
| `KH` (Kharif / monsoon) | Jun–Sep Y | mean T2M, mean of monthly T2M_MAX, RH, radiation, root-zone wetness; rainfall total |
| `RB` (Rabi / winter) | Oct Y – Mar Y+1 | mean T2M, RH, radiation, wetness; rainfall total; `RB_TMAX_FM` = mean monthly T2M_MAX in Feb–Mar Y+1; `RB_TMIN_DJF` = lowest monthly T2M_MIN in Dec Y – Feb Y+1 |
| `SM` (Summer) | Mar–May Y | mean T2M, mean monthly T2M_MAX, rainfall total |
| `AN` (whole year) | Jan–Dec Y | mean T2M, RH, wetness; rainfall total |

Rainfall totals are PRECTOTCORR (mm/day) × days in each month, summed. A state's value is the mean over its locations.

**SoilGrids** (mean prediction): thickness-weighted mean of the 0–5, 5–15 and 15–30 cm layers, each divided by
its `d_factor` (pH; organic carbon g/kg; total N g/kg; clay and sand %; CEC cmol(+)/kg). SoilGrids has no data for
built-up land and water, so each soil location is offset 0.15° from the weather location (first offset that
returned data, in the order (+,+), (+,−), (−,+), (−,−)).

## Credits

- NASA POWER: "These data were obtained from the NASA Langley Research Center (LaRC) POWER Project funded
  through the NASA Earth Science/Applied Science Program."
- SoilGrids: Poggio, L. et al. (2021). SoilGrids 2.0: producing soil information for the globe with quantified
  spatial uncertainty. *SOIL* 7, 217–240. Licence CC BY 4.0.
- data.gov.in releases: Government Open Data License – India.
- FAO ECOCROP: Food and Agriculture Organization of the United Nations.
- Kaggle datasets: see each dataset page for its licence and citation.

---

## v2 verification status (2026-12-01)

Full details: `reports/DATASET_PROVENANCE_REPORT.md`, `reports/DATASET_AUTHENTICITY_REPORT.md`, `reports/PROVENANCE_MIRROR_CHECKS.csv`.

| File | Matched to a public copy? | Status |
|---|---|---|
| `base_kaggle/*.csv` (5 files) | Exact SHA-256 match: github.com/gnatnib/crop_yield_prediction @ 8477c251 (+3 more repos for yield_df.csv) | Integrity VERIFIED; Kaggle page/licence not readable (UNVERIFIED) |
| `district_apy/crop_production_district.csv` | Exact match: ritveek19/EDA_CropProduction @ 072b0d24 (+2 repos); 1997–2014 totals agree with the DES-sourced India Data Portal extract for 97–98% of keys | Integrity VERIFIED; data.gov.in licence page unreachable (GODL-India UNVERIFIED) |
| `imd_rainfall/*.csv` | Exact match: Osprey-DS/Rainfall-Measurement-in-INDIA-in-the-time-of-1901-to-2015 (master) and Subhankar29/Block-chain-based-smart-farmer-Insurance (master); values identical to an independent 1901–2017 copy | Integrity VERIFIED; licence UNVERIFIED |
| `ecocrop/EcoCrop_DB.csv` | Exact match: OpenCLIM/ecocrop main @ f13577f4 (OGL v3.0, DOI 10.5281/zenodo.10843625) | VERIFIED as the OpenCLIM copy |
| `nasa_power/...csv` | No public copy; API refused from the build environment | **UNVERIFIED** — only 1 of 693 rows is rebuilt from a saved API answer (`tests/fixtures/`); the API version v2.10.1 rests on a note in that fixture |
| `soilgrids/...csv` | No public copy; API refused from the build environment | **UNVERIFIED and FLAGGED** — ISRIC documentation (FAQ last updated 2026-01-27) says the SoilGrids REST service was temporarily paused, which conflicts with "downloaded November 2026" above. No cached API answers are shipped. The results do not depend on these values (ROBUSTNESS_AND_ABLATION_REPORT) |

Corrections to the text above:
* "downloaded November 2026" (NASA POWER, SoilGrids) is the project's own record and cannot be confirmed; no request log exists.
* The tests rebuild **one** NASA row from a saved answer and **one** SoilGrids row from numbers typed into the test, not from saved API answers.
* In the district APY file, "production (t)" is not tonnes for every crop (coconut in nuts, cotton and jute in bales). The 8 PRAMANA crops are in tonnes.
* NASA POWER asks for this acknowledgement: "The data was obtained from National Aeronautics and Space Administration (NASA) Langley Research Center's Prediction Of Worldwide Energy Resources (POWER) project funded through the NASA Earth Science Division."
* To verify NASA POWER and SoilGrids independently, run `python scripts/verify_refetch.py` on a machine with normal internet access. It writes the raw answers, timestamps, checksums and a comparison to `data/verification/<UTC time>/` and never touches this folder. If the SoilGrids REST API is still paused, it records the exact error; ISRIC's WCS service is the documented alternative (not implemented).

## External data added in v2 (untouched test 2015–2017)

| File | Source | Licence | Status |
|---|---|---|---|
| `data/external/idp_apy_8crops_1997_2017.csv` (extract) | India Data Portal "Crop Wise Area Production Yield" (source: DES, MoA&FW), public copy github.com/Suryansh2301/crop-prediction @ e7223397 (SHA-256 in `data/external/EXTRACT_INFO.json`) | Open Data Commons Attribution (confirmed on the IDP page) | Matches the local APY file on the overlap (99.2% of state yields within 1%) |
| `data/external/raw/Sub_Division_IMD_2017.csv` | IMD sub-divisional monthly rainfall 1901–2017 (data.gov.in), public GitHub copy | as IMD row above | Value-identical to the local file for 1901–2015 |

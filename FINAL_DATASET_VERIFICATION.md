# Final dataset verification (v2.2, Task 1)

**Scope**
* Every dataset that PRAMANA uses.
* What could be verified independently, how, and with what result.
* What could not be verified, and what v2.2 does about it.

**Evidence**
* `reports/PROVENANCE_MIRROR_CHECKS.csv`
* `reports/DATASET_MANIFEST.csv`
* `data/verification/*`
* `data/external/EXTRACT_INFO.json`
* `FREEZE_v22.json`

## 1. Verification status

| Dataset | Used in v2.2 | Independent verification | Status | Licence |
|---|---|---|---|---|
| DES district APY 1997–2014 (data.gov.in copy) | Yes: yields, history | Byte-identical (SHA-256) to 3 public GitHub copies. Totals agree with the DES-sourced India Data Portal series for 97–98% of keys. | **VERIFIED** | GODL-India (data.gov.in releases) |
| India Data Portal APY extract (DES), pinned commit e7223397 | Yes: 2015–2017 development, 2018–2022 final test | Raw file SHA-256 fe10fbf1… is checked on every extraction. On 1997–2014 it agrees with the project data (99.2% of state yields within 1%). Units are Hectare/Tonnes in every row (asserted in the code). | **VERIFIED** (copy and content) | ODC-By (named on the IDP page, Phase 1) |
| IMD sub-division monthly rainfall 1901–2015 and 1901–2017 releases | Yes: Weather agent and the panel (rainfall only) | Byte-identical to 2 public copies; values identical to an independent 1901–2017 copy | **VERIFIED** | GODL-India |
| FAO ECOCROP (OpenCLIM copy) | Yes: Crop Requirement ranges | Byte-identical to the OpenCLIM repository | **VERIFIED** (copy) | FAO terms, not re-read in v2.2 |
| Kaggle "Crop Yield Prediction Dataset" (patelris) | Base-paper reproduction only | Byte-identical to 4 public GitHub copies. The Kaggle page names FAO and World Bank as sources. | Integrity **VERIFIED**; licence **UNVERIFIED** | Not visible on any page reachable here |
| NASA POWER monthly point data | **No** (excluded from v2.2) | Re-fetch blocked (section 2). Rainfall agrees with IMD gauges (Phase 1). | **UNVERIFIED** | Open; citation requested (section 3) |
| SoilGrids 2.0 state means | **No** (excluded from v2.2) | Re-fetch blocked. Its recorded download date conflicts with the ISRIC FAQ (REST API paused). | **UNVERIFIED and FLAGGED** | CC BY 4.0 (Poggio et al. 2021) |
| Soil Health Card N/P/K | No | Available only for 2023–25; unreachable from here; no moisture data | Not used; **nothing imputed** | ODC-By (IDP) |

## 2. Re-acquisition attempts in v2.2 (2026-12-02)

Every endpoint was requested through the workspace's network proxy. Each request was refused before reaching the site (`CONNECT tunnel failed, response 403`). The log is in `data/verification/<UTC>_v22-attempt/attempts.log`.

| Endpoint | Purpose | Result |
|---|---|---|
| `power.larc.nasa.gov/api/temporal/monthly/point` (JSON) | NASA POWER monthly re-fetch | Blocked (403 at proxy) |
| `power.larc.nasa.gov/api/temporal/daily/point` (CSV) | Daily Tmax for degree-days (Task 6) | Blocked |
| `rest.isric.org/soilgrids/v2.0/properties/query` | SoilGrids REST | Blocked. The documentation page returned "robots.txt unreachable" via the fetch tool. |
| `maps.isric.org` WCS GetCapabilities | Authorised WCS alternative to REST | Blocked |
| `files.isric.org/soilgrids/latest/data/` | Official downloadable rasters (VRT/GeoTIFF) | Blocked |
| `imdpune.gov.in` gridded temperature | Daily temperature (Task 6) | Blocked |
| `data.gov.in` | Licence page, newer rainfall | Blocked |

**Result: BLOCKED.** No restriction was bypassed: no mirrors or caches were used, and the files were not rebuilt by hand.

The user's Windows PC, which could run `scripts/verify_refetch.py`, was offline at every check: the start of v2.2, the freeze and report writing.

### SoilGrids provenance conflict

* **The conflict is unresolved.** v2.1 recorded a REST download in November 2026, while the ISRIC FAQ (updated 2026-01-27) says the REST API was paused.
* **Legitimate options remain.** The official WCS service (`maps.isric.org`) and the downloadable rasters (`files.isric.org/soilgrids/latest/`) are the routes to rebuild state means. Both were blocked here.

### Missing weather for 2016–2022

* **Gaps:**
  * 358 of the 563 records of 2015–2017 lack NASA temperature.
  * Every 2018–2022 season lacks both NASA weather and IMD sub-division rainfall.
* **What exists:** monthly sub-division rainfall after 2017 is published only in IMD reports and parliamentary answers (PDF), or as annual totals in the RBI Handbook. None is a downloadable, checksummed series compatible with the 1901–2017 file.
* **Not done:** transcribing PDF tables would create un-auditable values, so it was not done. **Nothing was fabricated or imputed:** rainfall is marked missing (`rain_missing = 1`).

## 3. What v2.2 does about unverified inputs

**NASA POWER and SoilGrids are excluded from the primary configuration** (`pramana.data.panel.mask_unverified`). The predictor, every agent and every threshold run without them.

The cost was measured fairly on development years (`FINAL_MODEL_BENCHMARKS.md`):

| Comparison, rolling origin 2004–2017 | Change in mean \|log error\| | 95% CI |
|---|---|---|
| Adding NASA POWER anomalies | −0.0006 | −0.0022 to 0.0011 |
| Adding SoilGrids soil | +0.0003 | −0.0001 to 0.0007 |

Neither difference is distinguishable from zero, so the exclusion costs no measurable accuracy.

**Soil Agent.** In v2.2 it uses only a soil test supplied by the user, labelled "user supplied". Otherwise it abstains and the case lists "soil missing".

## 4. Licence notes

| Source | Licence | Required action |
|---|---|---|
| NASA POWER | AWS Open Data registry: <cite index="40-2">there are no restrictions on the use, access, and/or download of data from the NASA POWER Project</cite>; the project requests citation. NASA's Earth science policy: <cite index="47-2">unless the content is marked with a use restriction or license, data provided from a NASA-led mission are licensed as Creative Commons Zero (CC0)</cite>. | Cite the POWER project if NASA data are used again |
| GODL-India (data.gov.in: APY, IMD) | <cite index="34-1">Gazette notified on February 13, 2017</cite>; it <cite index="34-1">allows users to consume datasets available on OGD platform for commercial as well as non-commercial purposes</cite>. | Attribution: provider, source and licence must be stated; see `data/raw/SOURCES.md` |
| Kaggle (patelris) | The dataset page shows only that the data come from FAO and the World Bank. A licence was not visible from here. | **UNVERIFIED**: record it from a browser before any redistribution |

## 5. Remaining actions (need an internet-connected machine)

1. Run `python scripts/verify_refetch.py`. It saves request URLs, raw responses, UTC times and SHA-256 values to `data/verification/`.
2. **SoilGrids:** rebuild the state means from WCS or the official rasters. Compare them with `data/raw/soilgrids/`; only then could soil re-enter.
3. **IMD gridded daily rainfall and temperature for 2018 onward:** these would let the Weather agent and degree-day heat checks work in recent years.
4. **Licences:** save the Kaggle and data.gov.in licence pages.

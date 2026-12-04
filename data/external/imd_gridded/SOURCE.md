# IMD gridded rainfall and maximum temperature (state x year reduction)

* **Publisher:** India Meteorological Department (IMD), Pune, Climate Monitoring and Prediction Group.
* **Products:**
  * Rainfall 0.25° daily: https://imdpune.gov.in/cmpg/Griddata/Rainfall_25_Bin.html (Pai et al. 2014, MAUSAM 65(1):1-18).
  * Maximum temperature 1° daily: https://imdpune.gov.in/cmpg/Griddata/Max_1_Bin.html. IMD notes that from 2008 the grid uses about 180 real-time stations.
* **Years:** 1997–2024. The 56 raw yearly files were downloaded and reduced in the browser on 2026-12-05. Their byte counts and SHA-256 are in `imd_source_files_sha256.csv`. The raw files are not stored here (about 750 MB).
* **Licence / terms:**
  * IMD publishes these grids for research download and asks users to cite them; the citation request is shown on the download page.
  * No formal open licence is stated, so the raw files are not redistributed.
  * The state aggregates here are derived statistics with citation.
* **State assignment:**
  * Cell map: `cell_state_map.json`, built by `scripts/browser/build_cell_state_map.py`.
  * Boundaries: DataMeet `states.geojson`, CC BY 4.0, SHA-256 efef67f6d4bf892b3a46090f18861ce20330f3378428197225a43310ff64377f.
  * These are not official Survey of India boundaries.
* **Reduction code:** `scripts/browser/imd_extract.js`. Format of the compact file: see the comments in that script and in `scripts/39_imd_gridded_features.py`.
* **Transfer check:** every year line was transferred with a SHA-256 computed in the browser and re-checked here (28 of 28 identical).
* **Agreement with the IMD sub-divisional series (1997–2017):** see `reports/tables/final/imd_vs_subdivision.csv`. Median within-state correlation:
  * 0.87 for Jun–Sep;
  * 0.96 for Oct–Mar;
  * 0.95 for the whole year.

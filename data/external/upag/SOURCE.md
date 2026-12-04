# UPAg state yields 2018-19 to 2024-25 (5 crops)

* **Publisher:** Unified Portal for Agricultural Statistics (UPAg), Ministry of Agriculture & Farmers Welfare. The dashboard credits "Source: DA&FW".
* **Dashboard:** "APY Major States", https://upag.gov.in/dash-reports/apymajorstates, served by https://dash.upag.gov.in/apymajorstates.
* **Retrieved:** 2026-12-05 in the browser, with `scripts/browser/upag_extract.js`, which calls the dashboard's own data callback.
* **Content:**
  * Metric: yield (kg/ha).
  * Crops: Rice, Wheat, Maize, Jowar, Soybean.
  * Seasons: Kharif, Rabi, Summer, Total.
  * Years: 2018–2024, where year Y means agricultural year Y–(Y+1).
  * The dashboard marks only 2026-27 as an advance estimate.
* **Coverage:** "major states" only. Potato, cassava and sweet potato are not on the dashboard.
* **File:** `upag_yield_kg_ha.txt`, SHA-256 294122b3a4d8ee442e7e16f5b0e1e15e4c141a0f986db797b7c4e83115d121eb. It is identical to the browser copy.
* **Open API:** https://data.upag.gov.in requires a registered account and was not used.
* **Licence / terms:** public government dashboard. No open licence is stated, so treat it as "cite, do not redistribute in bulk".
* **Compatibility with the project panel (DES district APY) on 2018–2022:** `scripts/42_upag_compatibility.py`. 66 of 179 series are compatible (median |log ratio| ≤ 0.05).

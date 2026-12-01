# Agronomic knowledge report (Phase 8)

**Files:**
* `reports/AGRONOMIC_THRESHOLD_REGISTER.csv`: 153 thresholds and assumptions, each with variable, crop, value, unit, growth stage, geographic applicability, file:line, source, DOI/URL, classification and verification status.
* `reports/VERIFIED_REFERENCES.bib`: 23 entries. Every field was confirmed from a publisher, DOI or official page, or (base paper) from its PDF. Unconfirmed fields are omitted or marked.

**Method:** each cited source was looked up and read where accessible, to check whether it supports the *number* used, not only the idea.

**No agronomy expert has reviewed this system, and nothing is labelled expert-reviewed.**

## 1. Summary of the register

| Verification status | Count | | Classification | Count |
|---|---:|---|---|---:|
| VERIFIED (source supports the number) | 52 | | engineering assumption | 91 |
| PARTLY SUPPORTED | 13 | | database-derived (ECOCROP) | 32 |
| NOT SUPPORTED | 5 | | official-statistics-derived (IMD, DES) | 16 |
| UNVERIFIED (no external source found; mostly design constants) | 83 | | literature-derived | 11 |
| | | | calibrated on data | 3 |

## 2. What is confirmed

* **ECOCROP:** all 104 values used are copied correctly from `EcoCrop_DB.csv`, and FAO's live sheets for maize and wheat match. KTMP is ECOCROP's killing temperature during early growth.
* **IMD rainfall departure categories** (large excess ≥ +60%, excess +20 to +59, normal −19 to +19, deficient −20 to −59, large deficient −60 to −99, no rain −100) match IMD's official legend.
* **DES irrigated-area shares** (Agricultural Statistics at a Glance, Table 14.4, 2007-08): all 26 values match.
* **Rajendiran et al. 2020** (Indian Farming 70(3):18–21) exists. Its three-class soil-fertility table matches the project's organic-carbon and available-N/P/K bands, and an ICAR-IISS 2021 article gives the same bands.
* **Lobell et al. 2012** (Nature Climate Change) supports "> 34 °C accelerates wheat senescence in northern India", as a daily-maximum exposure.

## 3. What is not supported, or only partly

| Threshold | Finding |
|---|---|
| Heat thresholds, all crops | **Metric mismatch.** The code compares them with the Feb–Mar (or season) mean of NASA POWER's monthly maximum temperature, which is much hotter than a typical day. 62% of Rabi wheat seasons and 83% of Rabi potato seasons "exceed" their thresholds. This is why the Crop Requirement score varies by crop but not with prediction error (`VERIFICATION_CALIBRATION_REPORT.md` §1). |
| Maize and soybean 38 °C | Not supported. Hatfield & Prueger 2015 and Luo 2011 give about 35 °C for pollen viability and sterility. |
| Sorghum 40 °C | Partly supported. Damage begins near 33 °C; seed set fails completely near 40 °C. |
| Rice 35 °C | Partly supported. Jagadish et al. 2007 report ≥ 33.7 °C spikelet temperature for ≥ 1 h at anthesis. |
| Potato, sweet potato, cassava | Not supported. The cited source gives no numbers for these crops. |
| Yield ceilings (8 crops) | Uncited expert constants. Only rice and wheat are partly supported by published yield potentials. The maize ceiling (10 t/ha) gives a WARNING on a genuine official state yield of 9.12 t/ha. |
| Season windows | Partly supported. Jun–Sep is the IMD south-west monsoon. The APY "Summer" label does not always match Mar–May: Odisha "Summer" wheat is a Rabi crop, handled in v2 by the established-cultivation rule. |

## 4. Decision taken in v2

* **No threshold values were changed.**
* The literature values refer to daily or anthesis-hour temperatures, so substituting them while keeping the monthly-maximum metric would be scientifically wrong. Fixing it properly needs daily data, which the project does not have.
* **The thresholds are labelled as engineering assumptions in `configs/crop_requirements.yaml`** and in the register.
* **Their influence on decisions is measured, not assumed.** Removing the whole Crop Requirement agent changes neither real-error ranking nor false rejection on the benchmark. It lowers entry-error flagging by about 2 points (`ROBUSTNESS_AND_ABLATION_REPORT.md` §1). The v2 risk model does not use the Crop Requirement score.
* Recommended fix (future work): daily degree-days above crop thresholds during the sensitive stage, from a daily product (IMD gridded or POWER daily), with the published thresholds.

## 5. Unresolved expert-set constants and their sensitivity

* **Listed in full:** `AGRONOMIC_THRESHOLD_REGISTER.csv` (classification "engineering assumption") and the agent notes.
* **What was tested:**
  * whole-agent ablations, which bound the combined effect of each agent's constants;
  * decision thresholds at their bootstrap p5/p95;
  * label definitions (10/20%, 15/30%, 20/40%);
  * risk-model regularisation.

  See `ROBUSTNESS_AND_ABLATION_REPORT.md` §1–2.
* **Not tested one by one:**
  * the Historical agent's envelope factors (2.5× / 0.25×);
  * its z-score warning level (3.5);
  * its σ floors.

  These matter for v2.1, because they drive the Part A veto and the claim gate. Their individual sensitivity is **UNVERIFIED** and listed as a remaining task.

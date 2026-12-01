# Dataset authenticity report (Phase 1)

**Question:** are the data used in the experiments genuine, and what kind of values are they?
* "Integrity verified" means the local file is byte-identical to an independent public copy.
* It does **not** mean the public copy was compared with the original publisher. That was not possible, because the publisher sites refused access from the build environment.

## Verdicts

| Dataset | Classification | Integrity | Identity of source | Verdict |
|---|---|---|---|---|
| Kaggle patelris (base paper) | Derived compilation of reported national statistics (FAOSTAT, World Bank) | **VERIFIED**: exact SHA-256 match with 4 independent GitHub copies | PARTLY VERIFIED (Kaggle page unreadable) | **Genuine.** Also reproduces the paper's row counts exactly. |
| DES district APY 1997–2015 | Reported official statistics | **VERIFIED**: exact match with 3 GitHub copies | PARTLY VERIFIED: agrees with the DES-sourced India Data Portal series (99.2% of state yields within 1%) | **Genuine** |
| IMD sub-divisional rainfall and district normals | Gauge-based observations (area-averaged) | **VERIFIED**: exact match with 2 GitHub copies; value-identical to an independent 1901–2017 copy | PARTLY VERIFIED | **Genuine** |
| FAO ECOCROP (OpenCLIM CSV) | Expert database | **VERIFIED** against OpenCLIM main | VERIFIED as OpenCLIM's copy of FAO ECOCROP. The agronomy check found 0 of 104 used values differing, and FAO's live sheets for maize and wheat match. | **Genuine** |
| NASA POWER, state × season file | Reanalysis and satellite-derived estimates, aggregated by this project | **UNVERIFIED**: no public copy; API refused here. 1 of 693 rows rebuilt from a saved answer. | PARTLY VERIFIED: endpoint and parameters match NASA documentation | **Plausible, not verified** (see the indirect evidence below) |
| SoilGrids, 53 points | Machine-learning modelled soil map values, aggregated by this project | **UNVERIFIED**: no public copy, no cached answers; API refused here | **FLAGGED**: ISRIC documentation (FAQ last updated 2026-01-27; overview page 2025-12-18) says the REST service was temporarily paused, which conflicts with the recorded "downloaded November 2026" | **Provenance unverified, with a documented conflict** |
| India Data Portal APY extract (v2) | Reported official statistics | SHA-256 recorded; GitHub copy pinned to a commit | VERIFIED that the IDP page names DES as source and ODC-By as licence | **Genuine** (for the untouched test) |

## Indirect evidence for NASA POWER (not proof)

* **Kharif rainfall from NASA agrees with the independent IMD gauge record:**
  * correlation 0.66, or 0.78 on log scale;
  * within-state year-to-year anomalies correlate at 0.58;
  * agreement is poor only in the north-eastern hill states, which is expected for a 0.5° grid (`reports/tables/p2_imd_nasa_agreement_by_state.csv`).
* Temperature, humidity and radiation lie in physically plausible ranges.
* The 2002 monsoon drought appears in both NASA and IMD.

## Why the uncertain sources do not drive the conclusions

| Source | Where it enters | Effect if it is removed |
|---|---|---|
| SoilGrids | Soil agent, three inputs of the risk model, two features of M6 | No measurable effect on the benchmark: the Soil agent ablation, the risk model without soil inputs (AUROC 78.9% vs 79.5%) and M6 without soil (`ROBUSTNESS_AND_ABLATION_REPORT.md`, `MODEL_COMPARISON_REPORT.md` §5) |
| NASA POWER | Temperature, humidity, radiation and soil-wetness anomalies | Risk model without weather inputs: AUROC 79.9% vs 79.5%. On the untouched 2016–2017 records NASA inputs are absent, and v2.1 still reached the reported results. |

## What would settle the open items

1. Run `python scripts/verify_refetch.py` on a machine with internet access and add the resulting `data/verification/<time>/comparison.json` to the project.
2. If the SoilGrids REST API is still paused, rebuild the soil file from ISRIC's WCS service (not implemented) and compare.
3. Record the Kaggle and data.gov.in licence pages from a browser (screenshots or saved HTML).

## Synthetic, imputed and derived values

* **No observation in the integrated dataset is synthetic.**
* History-feature fallbacks (3-year mean → training crop mean) are imputations and are flagged in the `*_missing` columns.
* The benchmark's categories C, F, H and J are deliberately synthetic stress tests, labelled as such. They are never mixed with genuine observations in any headline result.

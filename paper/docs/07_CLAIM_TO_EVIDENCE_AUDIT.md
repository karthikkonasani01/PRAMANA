# Claim-to-evidence audit of `main.tex`

Every number in the manuscript was traced to a saved project file. Paths are relative to the project root. "Recomputed" means re-derived from saved CSVs during manuscript preparation (no model was retrained).

## Data and protocol
| Claim | Value | Source | Status |
|---|---|---|---|
| States in panel | 32 | `reports/tables/v22_final/cases_pred.csv.gz`, `data/processed/panel_v22_dev_1997_2017.csv.gz` (recomputed) | ✔ |
| Development panel | 3,618 records 1997–2017 | same panel file (recomputed) | ✔ |
| Predictor training | 3,201 records 1997–2015 | docs/final/FINAL_MODEL_SPECIFICATION.md | ✔ |
| Risk-model training | 2,485 OOF cases 2004–2017 | docs/final/FINAL_MODEL_SPECIFICATION.md | ✔ |
| Forward-chained set | 1,753 cases 2008–2017, 226 unreliable | docs/final/PAPER_READY_RESULTS_V23.md | ✔ |
| Benchmark | 1,020 records, 75 unreliable | cases_pred.csv.gz (recomputed) | ✔ |
| Independent | 132 records, 18 states, 5 crops, 11 unreliable | `reports/tables/final/independent_*` (recomputed) | ✔ |
| UPAg match | 66 series, median abs log ratio 0.0003 | docs/final/FINAL_DATASET_VERIFICATION.md | ✔ |

## Base-paper reproduction
| Claim | Source | Status |
|---|---|---|
| 28,242→4,048→3,384→3,142 rows; R² 99.99% random split; twins in training | BASE_PAPER_REPRODUCTION_FINAL.md | ✔ |
| Temporal GBR R² 94.75, MAPE 16.6; crop-mean 94.01, 15.6 | same | ✔ |
| MAE 0.0182 not reproduced, ratio ≈3.4×, 11 hypotheses | same; `scripts/41_base_paper_mae_extra.py` | ✔ |
| Base paper: six crops; rainfall, temperature, pesticide inputs | base paper PDF; H5 in repro report | ✔ |

## Equations (checked against code)
| Eq. | Implementation | Status |
|---|---|---|
| (1)–(2) history mean + ridge on residual, α=1000 | docs/final/FINAL_MODEL_SPECIFICATION.md (M6-H) | ✔ |
| (3) normalised conformal, σ=max(sd,0.05), q at ⌈0.8(n+1)⌉/n, method="higher" | `pramana/agents/yield_agent.py::calibrate_normalized` | ✔ |
| Not-calibrated rule (n_prev<3) | `YieldPredictionAgent.MIN_RECORDS_CALIBRATED = 3` | ✔ |
| (4) unreliable APE>0.30; reliable ≤0.15; borderline excluded from AUROC | `configs/engine.yaml` (reliable_ape, unreliable_ape); `benchmark_eval.pred_metrics` | ✔ |
| (5)–(6) LR C=0.1, Platt a=0.6673, b=−0.4452, 761 cases | docs/final/FINAL_MODEL_SPECIFICATION.md | ✔ |
| (7) τ_F=0.2686, τ_A=0.1918, H/S definitions | docs/final/FINAL_MODEL_SPECIFICATION.md | ✔ |
| (8) claim z, 2.381 = 95th pct genuine 2004–17 | docs/final/FINAL_MODEL_SPECIFICATION.md | ✔ |

## Results
| Claim | Value | Source | Status |
|---|---|---|---|
| M6-H 2018–22 | R² 96.59, MAPE 11.28, MAE 0.509, RMSE 1.188 | docs/final/PAPER_READY_RESULTS_V23.md / docs/history/v2.2/FINAL_MODEL_BENCHMARKS.md | ✔ |
| Baselines v2.1 / 3-yr / last year | Table II | docs/history/v2.2/FINAL_MODEL_BENCHMARKS.md | ✔ |
| Paired bootstrap differences | −0.0093, −0.0079 with CIs | docs/history/v2.2/FINAL_MODEL_BENCHMARKS.md | ✔ |
| Coverage 86.1%; non-calibrated 63.3% of 49 | recomputed from cases_pred.csv.gz | ✔ |
| Weather/soil add no gain for predictor | docs/history/DEVELOPMENT_LOG.md / docs/final/FINAL_DATASET_VERIFICATION.md | ✔ |
| Table III (v2.2 vs v2.3) | all cells | docs/final/PAPER_READY_RESULTS_V23.md | ✔ |
| Rainfall removal: 2,426 cases, 13.6→4.7, 30.0→66.7 | docs/verification_v2.3/VERIFICATION_ROOT_CAUSE_REPORT.md §3 | ✔ |
| Dev V3: AUROC 78.4, FA 36.7, coverage 69.2 | docs/final/PAPER_READY_RESULTS_V23.md | ✔ |
| Mean risk 12.0 vs 7.35 | docs/final/PAPER_READY_RESULTS_V23.md | ✔ |
| 8 candidates; +0.43, +0.11, −4.14 with CIs | docs/final/FINAL_VALIDATION_REPORT.md | ✔ |
| LR 80.0/79.5; RF 89.1/78.6 | docs/verification_v2.3/VERIFICATION_PERFORMANCE_BOTTLENECK_REPORT.md | ✔ |
| Coverage policy 2018–22: FA 41.33, cov 68.8, CI −19.7 to −3.0 | `reports/tables/post_validation/policyA*.{json,csv}` | ✔ |
| Table IV | all cells | `reports/tables/final/independent_{prediction,verification,claims}.csv` | ✔ |
| Entry errors 2018–22: 88.29 FLAG, 0.22 ACCEPT; genuine 2.65 FLAG | docs/final/PAPER_READY_RESULTS_V23.md | ✔ |
| 68/75 shock; 0.78% outside; AUROC 43.56 | `paper/figures/figure_data.json` (from frozen-engine decisions) | ✔ |
| FA by volatility quartile 88/88/93/33; n=981 | figure_data.json | ✔ |
| Shock vs rainfall r = 0.00 benchmark | `diag_weather_vs_shocks.csv` via bottleneck report | ✔ |
| 34 DES/UPAg discrepancies, 20 accepted | docs/final/FINAL_DATASET_VERIFICATION.md | ✔ |
| 195 tests | docs/final/POST_VALIDATION_EXPERIMENTS_REPORT.md | ✔ |
| Python 3.11.9, scikit-learn 1.9.1 | requirements-lock.txt | ✔ |

## Figures
| Figure | Generator | Data |
|---|---|---|
| Fig. 1 timeline, Fig. 2 architecture | TikZ in `main.tex` | schematic only, no data |
| Fig. 3 ROC / FA–coverage | `paper/make_figures.py` | v23_regression/cases_model_predictions.csv.gz, final/independent_cases_pred.csv.gz, post_validation/policyA.json |
| Fig. 4 failure | `paper/make_figures.py` | same + v22_final/cases_pred.csv.gz |

Note: the failure table in the bottleneck report used refit-V3 decisions; Fig. 4 uses frozen-engine decisions, so FA by quartile differs slightly from that report. The paper uses the frozen-engine values throughout.

## Citations
All 23 cited references were checked against publisher or indexing records (authors, title, venue, volume, pages, DOI). One correction was made: the page range for Niculescu-Mizil & Caruana (ICML 2005) could not be confirmed and was removed. The data citations [17] and [21] carry access dates. Two verified entries (Lobell 2012, Jagadish 2007) are in the .bib but are not cited, so they do not appear.

## Items deliberately not claimed
- No real-world anomaly-detection claim (Discussion states this explicitly).
- 2018–22 verifier results are labelled retrospective; only 2023–25 is called independent.
- No claim that M6-H beats the 3-year mean on 2023–25 (it does not on R²).

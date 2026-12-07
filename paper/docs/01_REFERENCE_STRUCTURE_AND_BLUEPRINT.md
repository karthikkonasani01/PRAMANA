# 1. Reference-paper structural analysis

Both papers were used for structure only. No text, figure, number or author detail was copied.

## Base paper: Hoque et al., IEEE Access 12 (2024) 47768–47786
| Aspect | What it does | What PRAMANA takes from it |
|---|---|---|
| Length/format | 19-page journal article, single column | Nothing; conference format chosen instead |
| Problem framing | Yield forecasting for six crops in India from rainfall, temperature and pesticide | Cited as the foundation; same country and problem |
| Method section | Data cleaning chain, model zoo (LR, DT, RF, GBR, etc.), hyper-parameter tuning, metric equations (MAE, MSE, R²) | Explicit equations for every component; reproduced cleaning chain 28,242→3,142 |
| Evaluation | Random 80/20 split, single accuracy table | Replaced by temporal protocol; leakage quantified (Sec. III-B, Table II) |
| Weak points found | Same-crop/same-year twins across split; MAE 0.0182 not reproducible | Reported as a finding, neutrally worded |

## Friend's paper: Cardio_Diag (6-page IEEE conference)
| Aspect | Pattern | Applied in PRAMANA |
|---|---|---|
| Template | IEEEtran `conference`, two columns, 10 pt body, 24 pt title | Same class and options |
| Author block | Name, department, institute, city/country, email | Four blocks, PVPSIT CSE; emails left as red placeholders |
| Front matter | Abstract (~200 words), Index Terms | Abstract ~250 words, 6 index terms |
| Sections | I Intro → II Related Work → III Method → IV Results → V Conclusion | Adds V Discussion (limitations/negative findings required by brief) |
| Visual density | One flow-box figure, compact booktabs tables | 4 figures (timeline, architecture, ROC/coverage, failure), 4 tables, 1 algorithm |
| References | ~15, IEEE style with DOIs | 23 cited, all verified |

# 2. Manuscript blueprint (as built)

| Section | Purpose | Evidence | Length |
|---|---|---|---|
| Abstract | Problem, method, three protocol-separated results, negative findings | Tables II–IV | ~250 words |
| I Introduction | Decision-maker's question; base-paper leakage as motivation; 4 contributions | Repro report | 0.6 col |
| II Related Work | Yield ML, leakage, conformal, calibration, abstention, missing data | 16 refs | 0.5 col |
| III-A Data | Unit, crops, sources, periods | Table I, Fig. 1 | 0.6 col |
| III-B Repro | Leakage check and MAE non-reproduction | BASE_PAPER_REPRODUCTION_FINAL.md | 0.3 col |
| III-C–F Method | Architecture, Eq. 1–8, agents, risk, decision | Fig. 2, Alg. 1, docs/final/FINAL_MODEL_SPECIFICATION.md | 1.6 col |
| III-G Evaluation | Metric definitions, bootstrap, software | Eq. in text | 0.3 col |
| IV-A Prediction | Untouched 2018–22 test | Table II | 0.4 col |
| IV-B Verification | Benchmark (labelled as previously inspected) | Table III | 0.4 col |
| IV-C Calibration/selection | Calibration gap, 8-candidate null result, coverage policy | Fig. 3 | 0.5 col |
| IV-D Independent | Pre-registered 2023–25 | Table IV | 0.4 col |
| IV-E Failure | Entry errors, shocks, volatility | Fig. 4 | 0.4 col |
| V Discussion | Interpretation, negatives, limitations, intended use | — | 0.8 col |
| VI Conclusion | Bounded summary, future data | — | 0.3 col |
| Declarations | Contributions, funding, COI, data/code, AI use | Placeholders where unknown | 0.2 col |

Title refinement: "Reliable Crop-Yield Prediction" → "Reliable State-Level Crop-Yield Prediction", because every result is at state level and the brief forbids implying broader scope.

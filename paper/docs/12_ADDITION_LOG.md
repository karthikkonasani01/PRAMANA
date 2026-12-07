# Addition log (manuscript round 2)

Baseline: `main.tex` at tag `paper-draft-v1`.

Checked by script: every original non-empty source line is still present verbatim except the four email placeholder lines. About 560 words were added. The PDF is six pages, with references ending at the bottom of page 6. Margins, font sizes, spacing and figure scaling are unchanged.

## Replacements (authorized)
| Location | Before | After |
|---|---|---|
| Author 1 | [email to be confirmed] | karthikkonasani2005@gmail.com |
| Author 2 | [email to be confirmed] | af805501@gmail.com |
| Author 3 | [email to be confirmed] | kumbhashirisha@gmail.com |
| Author 4 | [designation and email to be confirmed] | bvinaykumar@pvpsiddhartha.ac.in (no designation added) |

## Insertions
| # | Section | Inserted after | Content | Evidence |
|---|---|---|---|---|
| 1 | III-A, new paragraph "Integration and provenance" | "…summarise the periods." | State yield = summed district production / summed area (≥ 1,000 ha); season windows (Kharif, Rabi with next-year Jan–Mar, Summer, Whole Year; winter rice uses the monsoon window); gridded weather = mean of cells inside state polygon; SHA-256 checks; Autumn/Winter rice absent from UPAg | README.md data section; docs/history/DEVELOPMENT_LOG.md; docs/final/FINAL_DATASET_VERIFICATION.md |
| 2 | III-C Architecture | "…combine both." | Fixed order of components; agents never change the prediction; two routes to the decision (veto; Historical score/confidence/warning and Crop Requirement warning in the risk model); Weather/Soil explanatory; input provenance labels, no imputation | docs/final/FINAL_MODEL_SPECIFICATION.md §4 feature table; docs/history/v2.2/FINAL_AGENT_VALIDATION.md §4 |
| 3 | III-E Agents | "…is a Part A veto." | Reference to the new table; agent ablation (79.45→79.10; +0.07) | `reports/tables/final/diag_ablation.csv` |
| 4 | III-E, **new Table II** | same place | Role and evidence limitation of each agent. Existing Tables II–IV are renumbered III–V automatically, and all references update. | docs/history/v2.2/FINAL_AGENT_VALIDATION.md §1, §3; docs/final/FINAL_MODEL_SPECIFICATION.md |
| 5 | IV-E Failure analysis | "…0.00 on 2018–2022." | Heat-day correlation −0.01; why shocks are invisible to history-based inputs; deviations-only AUROC 75.1 of 79.4; why FLAG recall is low; untested coverage/revision hypothesis (labelled as untested) | docs/verification_v2.3/VERIFICATION_PERFORMANCE_BOTTLENECK_REPORT.md; `diag_weather_vs_shocks.csv`; `diag_ablation.csv` |
| 6 | V Discussion, intended use | "…can be regenerated." | How to extend PRAMANA: agent interface, admission criterion, re-derived thresholds; coverage policy is a wrapper and v2.3 stays default | `pramana/agents/base.py`; `pramana/engine/coverage_policy.py`; scripts/40 |

Not added, to stay within six pages:
- The submitted-value Weather asymmetry (a low claim in drought is never penalised).
- The seven implausible records kept aside for veto testing.
Both are documented in docs/history/v2.2/FINAL_AGENT_VALIDATION.md and README.md and can be added if space appears.

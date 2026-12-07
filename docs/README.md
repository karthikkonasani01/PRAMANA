# Documentation index

The audit of this public repository is in [`FINAL_GITHUB_PUBLICATION_AUDIT.md`](FINAL_GITHUB_PUBLICATION_AUDIT.md).

Reports that the code reads or writes stay where the code expects them: `reports/`, `FREEZE_*.json` and `FINAL_DATASET_MANIFEST.csv` in the repository root, and `data/*/SOURCE(S).md`. Everything here is a hand-written report, organised by stage.

## `final/` — current (v2.3 research release and final validation, 2026-12-05)
| Report | Contents |
|---|---|
| [`PAPER_READY_RESULTS_V23.md`](final/PAPER_READY_RESULTS_V23.md) | Consolidated research evidence used by the paper |
| [`FINAL_MODEL_SPECIFICATION.md`](final/FINAL_MODEL_SPECIFICATION.md) | Exact model, equations, thresholds and decision rules |
| [`FINAL_VALIDATION_REPORT.md`](final/FINAL_VALIDATION_REPORT.md) | Final optimisation and validation cycle (8 candidates, 2023–25 test) |
| [`POST_VALIDATION_EXPERIMENTS_REPORT.md`](final/POST_VALIDATION_EXPERIMENTS_REPORT.md) | Coverage-based policy (retrospective) and Work Package B |
| [`FINAL_DATASET_VERIFICATION.md`](final/FINAL_DATASET_VERIFICATION.md) | Data provenance, IMD gridded and UPAg checks |
| [`FINAL_SUPPORTED_RESEARCH_CLAIMS.md`](final/FINAL_SUPPORTED_RESEARCH_CLAIMS.md) | Claims that are and are not supported |
| [`FINAL_LIMITATIONS_AND_FUTURE_WORK.md`](final/FINAL_LIMITATIONS_AND_FUTURE_WORK.md), [`LIMITATION_RESOLUTION_MATRIX.md`](final/LIMITATION_RESOLUTION_MATRIX.md) | Limitations and their status |
| [`V23_VS_FINAL_COMPARISON.md`](final/V23_VS_FINAL_COMPARISON.md) | Regression protection between v2.3 and the final candidate |
| [`FINAL_RESEARCH_RELEASE_AUDIT.md`](final/FINAL_RESEARCH_RELEASE_AUDIT.md), [`FINAL_TEST_AND_REPRODUCIBILITY_REPORT.md`](final/FINAL_TEST_AND_REPRODUCIBILITY_REPORT.md) | Release audit and tests |
| [`FINAL_PROJECT_COMPLETION_REPORT.md`](final/FINAL_PROJECT_COMPLETION_REPORT.md), [`FINAL_PROJECT_STATUS.md`](final/FINAL_PROJECT_STATUS.md) | Completion assessment |

## `verification_v2.3/` — how the v2.3 verifier was diagnosed and built
[`VERIFICATION_ROOT_CAUSE_REPORT.md`](verification_v2.3/VERIFICATION_ROOT_CAUSE_REPORT.md), [`VERIFICATION_PERFORMANCE_BOTTLENECK_REPORT.md`](verification_v2.3/VERIFICATION_PERFORMANCE_BOTTLENECK_REPORT.md), [`VERIFICATION_MODEL_COMPARISON.md`](verification_v2.3/VERIFICATION_MODEL_COMPARISON.md), [`VERIFICATION_CALIBRATION_REPORT.md`](verification_v2.3/VERIFICATION_CALIBRATION_REPORT.md), [`VERIFICATION_TEST_REPORT.md`](verification_v2.3/VERIFICATION_TEST_REPORT.md), [`V2_2_VS_V2_3_VERIFICATION_RESULTS.md`](verification_v2.3/V2_2_VS_V2_3_VERIFICATION_RESULTS.md).

## `history/` — earlier stages, superseded but kept for the record
- Process: [`DEVELOPMENT_PLAN.md`](history/DEVELOPMENT_PLAN.md), [`DEVELOPMENT_LOG.md`](history/DEVELOPMENT_LOG.md), [`PROJECT_AUDIT_REPORT.md`](history/PROJECT_AUDIT_REPORT.md), [`PROJECT_COMPLETION_REPORT.md`](history/PROJECT_COMPLETION_REPORT.md), [`UPDATED_PROJECT_COMPLETION_REPORT.md`](history/UPDATED_PROJECT_COMPLETION_REPORT.md).
- v2.1: [`FINAL_PROJECT_REPORT.md`](history/FINAL_PROJECT_REPORT.md); earlier README: [`README_v1_to_v2.2.md`](history/README_v1_to_v2.2.md).
- `v2.2/`: agent validation, interval calibration, model benchmarks, verification results, software tests, independent audit, and the v2.1 vs v2.2 comparison.

Some code comments still mention a report by file name only. Look for it in the folders above.

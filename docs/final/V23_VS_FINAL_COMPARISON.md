# v2.3 vs final candidate: comparison and regression protection

**The final candidate is v2.3.** Under the pre-specified adoption rule no candidate qualified, so the frozen v2.3 release is retained unchanged.

The tables below show:
* each candidate against v2.3, with paired state-year cluster-bootstrap 95% CIs (1,000 resamples);
* evidence that nothing protected changed.

## 1. Development (forward-chained 2008–2017, 1,753 cases): the selection data

Differences are candidate minus V3. "Matched" means false acceptance at V3's acceptance rate (69.2%).

| Candidate | ΔAUROC | ΔAUPRC | Δ matched false acceptance | Δ FLAG recall at 5% FR | Qualifies |
|---|---|---|---|---|---|
| K1 cost-sensitive LR | +0.43 (−0.14, 1.01) | −0.79 (−2.00, 0.45) | −0.44 (−4.04, 1.87) | −0.88 (−3.57, 2.68) | no |
| K2 tuned LR (nested) | −0.41 (−1.18, 0.28) | −0.65 (−1.93, 0.57) | +1.77 (−2.16, 4.39) | −0.44 (−3.40, 2.79) | no |
| E1 LR + IMD weather / heat | +0.11 (−0.63, 0.79) | −0.67 (−1.78, 0.47) | 0.00 (−2.53, 3.39) | −1.33 (−4.49, 2.04) | no |
| K3 LR + interactions | −0.24 (−1.35, 0.75) | −0.39 (−3.82, 3.73) | +1.77 (−3.59, 5.12) | −2.21 (−6.32, 3.03) | no |
| K4 RBF SVM | **−4.14 (−6.01, −2.20)** | **−12.0 (−17.9, −6.5)** | +0.88 (−4.24, 5.14) | **−13.7 (−23.6, −2.0)** | no (worse) |
| K5 random forest | −0.29 (−1.92, 1.21) | −2.49 (−6.70, 2.11) | +2.65 (−3.18, 6.59) | −2.21 (−7.46, 3.40) | no |
| K6 LR + RF ensemble | +0.38 (−0.77, 1.47) | −0.70 (−2.43, 1.21) | 0.00 (−3.28, 3.76) | −0.44 (−4.26, 3.27) | no |
| E2 RF + IMD weather / heat | −0.17 (−1.70, 1.43) | −2.82 (−6.90, 2.18) | +1.33 (−2.93, 6.41) | −1.33 (−6.70, 5.08) | no |

## 2. Retrospective benchmark 2018–2022 (previously inspected; reporting only)

"Matched" means at the V3 refit's coverage (78.6%).

| Candidate | ΔAUROC | Δ matched false acceptance | Δ FLAG recall at 5% FR | Δ policy false acceptance |
|---|---|---|---|---|
| K1 | +0.35 (−0.33, 1.02) | +1.33 (−3.12, 2.82) | −1.33 (−7.47, 5.80) | +1.33 (0.00, 4.41) |
| K2 | +0.75 (−0.25, 2.00) | 0.00 (−4.17, 4.11) | +6.67 (−4.23, 12.50) | −1.33 (−5.82, 2.94) |
| E1 | −0.51 (−1.82, 0.73) | 0.00 (−6.94, 3.03) | 0.00 (−6.90, 7.25) | **+6.67 (1.64, 12.20)** |
| K5 | −0.20 (−2.84, 2.36) | +1.33 (−10.61, 7.60) | +2.67 (−6.85, 15.39) | +1.33 (−4.29, 7.70) |

No candidate shows a confidence-interval-supported benefit. The weather candidate E1 is **worse** on policy false acceptance (+6.7 points): its calibration accepted more cases.

## 3. Headline metrics: v2.3 (frozen) compared across periods

| Metric | Development 2008–17 (V3) | Benchmark 2018–22 (frozen engine) | Independent 2023–25 (frozen engine) | Target |
|---|---|---|---|---|
| AUROC | 78.35 | 73.46 | 79.56 (70.2–88.9) | ≥ 80 |
| False acceptance % | 36.73 | 52.00 | 63.64 (25.0–90.9) | ≤ 40 |
| FLAG recall % | 24.34 | 10.67 | 9.09 | ≥ 30 |
| Non-acceptance recall % | 63.27 | 48.00 | 36.36 | ≥ 60 |
| False rejection % | 5.36 | 2.53 | 3.77 (0.8–8.1) | ≤ 5 |
| Coverage % | 69.20 | 79.71 | 84.85 (75.0–92.9) | ≥ 70 |
| Accepted MAPE % (all-record MAPE) | 11.45 | 8.99 (11.28) | 9.08 (11.17) | — |

Targets met: false rejection and coverage. Not met: AUROC, false acceptance, FLAG recall, non-acceptance recall. These are reported as negative findings (`docs/verification_v2.3/VERIFICATION_PERFORMANCE_BOTTLENECK_REPORT.md`).

## 4. Regression protection

| Protected item | Check | Result |
|---|---|---|
| Frozen code, models, configs, web app | `git diff v2.3-release -- models configs pramana frontend` | empty |
| Frozen file hashes | `FREEZE_release_v23.json` vs disk (`test_frozen_release_files_unchanged`; `scripts/43` refuses to run otherwise) | 65 code / model / config files and 8 datasets identical |
| Quoted v2.3 values (R² 96.59, MAPE 11.28, coverage 86.08, AUROC 73.46, FA 52.0, entry errors 88.29 / 0.22, …) | `scripts/37_release_audit.py` | 30 / 30 PASS |
| v2.3 risk model reproducible | V3 refit vs frozen engine on 2018–22 | uncalibrated risks identical (maximum difference 0.0) |
| Tests | `pytest` | 190 passed (182 previous + 8 new) |
| Datasets and labels | Test / benchmark labels untouched; new data added under `data/external/{imd_gridded,upag}` only | — |
| Freeze history | Tags `v2.2-freeze`, `v2.2-final-test`, `v2.3-freeze`, `v2.3-freeze-2`, `v2.3-release` preserved; new `final-validation-prereg`, `final-research-validation` | — |

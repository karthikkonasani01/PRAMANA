# Verification performance bottleneck report

**Question.** Why does the v2.3 verifier stop at:
* AUROC ≈ 73–78 (target ≥ 80);
* false acceptance 52% (target ≤ 40%);
* FLAG recall 10.7% (target ≥ 30%);
* non-acceptance recall 48% (target ≥ 60%)?

Each candidate explanation below was tested with evidence. Tables are in `reports/tables/final/diag_*.csv`, `failure_analysis.csv`, `diag_weather_vs_shocks.csv` and `dev_*.csv`.

## Verdict per hypothesis

| Hypothesis | Test | Evidence | Verdict |
|---|---|---|---|
| **Underfitting / insufficient model capacity** | Logistic regression in-sample vs forward-chained AUROC; flexible models | Logistic regression in-sample 79.96 vs validation 79.45 (C = 0.1) and 79.49 (C = 1). Random forest in-sample 89.05 but validation 78.56. Interactions (K3) 78.11, SVM 74.21, ensemble 78.73 vs V3 78.35, all CIs include 0 or are negative. | **Not the cause.** More capacity only overfits. |
| **Overfitting** | Train/validation gap of V3 | Gap 0.5 points | Not the cause |
| **Too few unreliable training examples** | Learning curve | Validation AUROC 75.1 with 2 training years, 77.4 with 4, 79.1 with 6, 79.5 with all; with a 50% subsample of all years 78.8 | **Minor.** Plateau reached at about 1,000 cases; more data of the same kind would add little. |
| **Class imbalance** | Cost-sensitive (K1), tuned class weight (K2) | ΔAUROC +0.43 (−0.14, 1.01); matched false acceptance −0.44 (−4.04, +1.87) | **Not the cause.** Weighting moves the operating point, not the ranking. |
| **Model convergence** | max_iter 5000, lbfgs; identical frozen risks reproduced | Refit reproduces frozen risks to 0.0 | Not the cause |
| **Decision thresholds** | Matched-coverage comparison | At V3's coverage every candidate has similar false acceptance (31.9–35.0% development). The policy targets FA ≤ 40% at about 69% coverage in development; that target becomes 52% on 2018–2022 because the risk ranking is weaker there. | **Partly.** Thresholds trade coverage for false acceptance; they cannot create separation. Ranking the frozen v2.3 risks on 2018–2022 by accepted share:<br>• 50%: false acceptance 17.3%<br>• 60%: 28.0%<br>• 70%: 38.7%, non-acceptance recall 61.3%<br>• 78.7%: 48.0%<br>Part of the shortfall therefore comes from **threshold drift**: an absolute risk threshold set when unreliable cases were 12.9% of the data accepts more once they fall to 7.4%. A coverage-based policy would have been more robust, but choosing one now, after inspecting 2018–2022, would be data snooping, so it is **not adopted** (future work, to be validated prospectively). |
| **Temporal distribution shift** | Adversarial validation; event rate by year | A classifier separates 2013–2017 from 2018–2022 features with AUROC 76.0. Event rate fell from 12.9% (2008–2017) to 7.4% (2018–2022). Typical errors are smaller (median APE 0.06 vs 0.08–0.10), so the remaining unreliable cases are rarer and more idiosyncratic. | **A cause of the dev → benchmark drop** (AUROC 78.4 → 73.5). Calibration does not transfer across error regimes. |
| **Insufficient informative features** | Feature ablation; IMD weather candidates; weather vs shocks | Removing the history-dynamics group costs 3.0 AUROC points. The four prediction-vs-history deviation features alone (plus crop) give 75.2 of the 79.5. Adding complete verified IMD weather and heat evidence: +0.11 (−0.63, 0.79). Yield shocks vs rainfall departure r = 0.02 (dev) / 0.00 (benchmark); vs heat anomaly −0.08 / −0.01. | **The main cause.** See below. |

## Root cause: unreliable predictions are unannounced yield shocks

`failure_analysis.csv`:
* **91%** of the unreliable 2018–2022 cases (68 of 75) are years in which the official yield moved **more than 30% away from its 3-year mean**. The development share is 89%.
* Outside such shocks only 0.8% of predictions are unreliable.

M6-H is a history model, so a shock year is almost by definition a large error. The verifier's inputs describe the prediction and the history, which are the same information the predictor used. Nothing available before the official figure is published indicates which series will shock:
* **Within shock years the verifier's AUROC is 43.6** (no better than chance).
* The verifier mainly separates *volatile* series from *stable* ones. The unreliable rate in the most volatile quartile is 14.7% vs 3.3% in the least volatile.
* That is why **false acceptance is 88–93% in the three lower volatility quartiles but 31% in the top quartile**: shocks in normally stable series look exactly like normal years.
* Falls are harder than rises: false acceptance for over-predictions (yield fell) is 65.9% vs 32.4% for under-predictions.

**Why weather did not help.** A plausible extra signal would be a drought or a heat wave. Now that complete official IMD gridded rainfall and Tmax are available, that was tested directly. At state level the official yield shocks are **uncorrelated** with seasonal rainfall departure, dry spells and heat days. Likely reasons, which are hypotheses and not tested here:
* State averages hide district-level stress.
* Irrigation buffers rainfall.
* Many state-level "shocks" in DES/IDP data come from area or coverage changes, revised estimates or definitional differences rather than weather. This is consistent with the 34 cross-source discrepancies in `official_source_discrepancies.csv`.

**Why FLAG recall is low.** FLAG is limited to 5% false rejection of reliable cases. Because shocks cannot be anticipated, the top 5% of risk among reliable cases already overlaps most of the unreliable cases' risk range:
* FLAG recall at 5% false rejection: 39.8% in development and 26.7% on 2018–2022 at matched coverage (`bench_matched.csv`).
* The frozen policy recall is lower (10.7%) because Part A vetoes and the "has history" condition apply.

## What would be needed to reach the targets (future work, outside this cycle)

1. **Information that precedes the official figure and relates to the shock**, for example:
   * district-level or remote-sensing crop condition (NDVI or EVI at grain filling);
   * crop-cutting experiment summaries;
   * area revisions;
   * the advance estimates published by DA&FW before the final figure.
2. **District-level verification**, where weather and yield are better coupled.
3. **A label definition that separates "the prediction is wrong" from "the official figure changed definition"**, which needs expert curation.

None of these is a modelling change to the existing inputs. With the present information set, the evidence says the verifier is close to its attainable ranking (forward-chained AUROC about 78–79 in development).

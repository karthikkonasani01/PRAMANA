# PRAMANA: multi-agent agronomic verification for reliable state-level crop-yield prediction

PRAMANA (प्रमाण, "evidence") predicts the official yield of a crop for an Indian state, season and year, and decides whether that prediction, or a yield value submitted for it, can be trusted. Every check returns **ACCEPT**, **REVIEW** or **FLAG** with the evidence behind the decision.

Final-year B.Tech (CSE) project, Department of Computer Science and Engineering, Prasad V. Potluri Siddhartha Institute of Technology, Vijayawada.
Team: Konasani Karthik, Ayesha Farheen, Kumbha Sirisha. Guide: Mr. Vinay Kumar.
Maintainer: Konasani Karthik ([@karthikkonasani01](https://github.com/karthikkonasani01)).

Base paper: M. J. Hoque *et al.*, "Incorporating meteorological data and pesticide information to forecast crop yields using machine learning," *IEEE Access*, vol. 12, pp. 47768–47786, 2024, doi:[10.1109/ACCESS.2024.3383309](https://doi.org/10.1109/ACCESS.2024.3383309).

**Research paper:** [`paper/PRAMANA_manuscript_final.pdf`](paper/PRAMANA_manuscript_final.pdf) (IEEE conference format; LaTeX source in [`paper/`](paper/)).

## How it works

| Component | What it does | Where |
|---|---|---|
| **M6-H predictor** | Mean of the last ≤3 official log yields plus a ridge correction on history dynamics (trained 1997–2015) | `pramana/models/`, `models/pramana_v23.joblib` |
| **Conformal interval** | Normalised split-conformal 80% interval, calibrated on 914 forecast errors from 2013–2017 | `pramana/agents/yield_agent.py` |
| **Four agronomic agents** | Historical Evidence, Crop Requirement (FAO ECOCROP), Weather (IMD), Soil (user tests): vetoes, warnings and explanations | `pramana/agents/` |
| **Risk model** | Weather-independent logistic model of the chance of a >30% error, Platt-calibrated where history suffices | `pramana/engine/v23.py` |
| **Decision rule** | Veto → FLAG; high risk → FLAG; low risk with sufficient evidence → ACCEPT; otherwise REVIEW (abstains without history) | `pramana/engine/v23.py`, `models/engine_v23.yaml` |
| **Coverage policy** (optional, retrospective) | Accepts only the lowest-risk 74% of a year's eligible predictions; the frozen v2.3 rule stays the default | `pramana/engine/coverage_policy.py` |

The exact equations, features and thresholds are in [`docs/final/FINAL_MODEL_SPECIFICATION.md`](docs/final/FINAL_MODEL_SPECIFICATION.md).

## Results

Three evaluations are kept separate because they carry different weight:

| Evaluation | Records | Status | Key results |
|---|---|---|---|
| Prediction, 2018–2022 | 1,020 | Untouched until the predictor was frozen | R² 96.59%, MAPE 11.28%, 80% interval covers 86.1% |
| Verification, 2018–2022 | 1,020 (75 unreliable) | Inspected before v2.3 was designed (retrospective benchmark) | AUROC 73.5%; 52.0% of unreliable predictions accepted; 79.7% coverage; 88.3% of injected entry errors flagged |
| Independent, 2023–2025 | 132 (11 unreliable) | Pre-registered for the frozen v2.3 system | MAPE 11.17%; AUROC 79.6% (95% CI 70.2–88.9); 63.6% of unreliable predictions accepted (CI 25.0–90.9); 91.1% of entry errors flagged |

Main limitations: verification AUROC stays at 73–80%; most unreliable predictions are sudden yield shocks that history and state-level weather cannot anticipate; the independent test is small; all results are at state level. The full evidence, including negative results, is in [`docs/final/PAPER_READY_RESULTS_V23.md`](docs/final/PAPER_READY_RESULTS_V23.md) and [`docs/final/FINAL_LIMITATIONS_AND_FUTURE_WORK.md`](docs/final/FINAL_LIMITATIONS_AND_FUTURE_WORK.md).

The base paper's 99.99% R² comes from a random split in which every test row has a same-crop, same-year twin in training; under a temporal split its model is no better than a crop-mean baseline ([`reports/BASE_PAPER_REPRODUCTION_FINAL.md`](reports/BASE_PAPER_REPRODUCTION_FINAL.md)).

## Quick start

Python 3.11 (results were produced with 3.11.9 and the pinned versions in `requirements-lock.txt`).

```bash
git clone https://github.com/karthikkonasani01/PRAMANA.git
cd PRAMANA
python -m venv .venv
source .venv/bin/activate                # Windows: .venv\Scripts\activate
pip install -r requirements-lock.txt
python scripts/check_environment.py      # checks package versions and that every model loads
pytest -q                                # 195 tests
uvicorn pramana.api.app:app              # web app at http://127.0.0.1:8000, API docs at /docs
```

Without the two restricted datasets below, `pytest` reports 194 passed and 1 skipped, and the web app and the frozen v2.3 engine work normally.

## Data

Every dataset is listed with its source, download link and SHA-256 checksum in [`data/raw/SOURCES.md`](data/raw/SOURCES.md) and [`docs/final/FINAL_DATASET_VERIFICATION.md`](docs/final/FINAL_DATASET_VERIFICATION.md).

**Not included (licence could not be verified):** the base paper's Kaggle dataset (`data/raw/base_kaggle/`) and the FAO ECOCROP table (`data/raw/ecocrop/`). Download them from the links in `data/raw/SOURCES.md` into those folders before running the full pipeline (`run_all.py`), the base-paper reproduction or the 2023–2025 evaluation script; their checksums are verified automatically.

## Reproducing the paper's results

No step retrains a model; the frozen models in `models/` are scored again.

| Result | Command | Notes |
|---|---|---|
| 2018–2022 benchmark (Tables III–IV) | `git checkout v2.3-freeze-2 && python scripts/35_v23_regression_benchmark.py` | The script checks the code against `FREEZE_v23.json`, so run it at its tag; outputs match `reports/tables/v23_regression/` exactly |
| 2023–2025 evaluation (Table V) | `python scripts/43_independent_2023_2024.py` | Needs the restricted datasets |
| Coverage policy | `python scripts/45_policyA_evaluate.py` | Reproduces `reports/tables/post_validation/` exactly |
| Paper figures | `python paper/make_figures.py` | Built only from saved result tables |
| Full pipeline from raw data | `python run_all.py` | Needs the restricted datasets and `scripts/12a_extract_external.py --download`; see [`REPRODUCIBILITY_GUIDE.md`](REPRODUCIBILITY_GUIDE.md) |

`FREEZE_*.json` files record SHA-256 hashes of models, configurations and scripts at each freeze, and the tests check that the released files still match them. Git tags such as `v2.3-freeze`, `final-validation-prereg` and `policyA-prereg` mark the frozen and pre-registered states.

## Repository layout

```
pramana/          source: data integration, models, agents, engines (v23.py is the final verifier), API
models/           trained models and engine configurations (pramana_v23.joblib, engine_v23.yaml are final)
configs/          crop requirements, engine weights, states, seasons and splits
scripts/          numbered pipeline and evaluation scripts (run_all.py runs them in order)
tests/            pytest suite: leakage guards, frozen-file checks, engines, API
data/             raw and external data with sources and checksums; processed panels
reports/          generated reports, tables and figures (written by the scripts)
docs/             final reports (docs/final), verifier development (docs/verification_v2.3), history
paper/            manuscript PDF, LaTeX source, bibliography, figures and review documents
frontend/, dashboard/   web interface served by the API
results_archive/  frozen outputs of earlier versions (v1, v2.1)
notebooks/        walkthrough notebook
```

[`docs/README.md`](docs/README.md) lists every report. Earlier versions of this README (v1 to v2.2) are in [`docs/history/README_v1_to_v2.2.md`](docs/history/README_v1_to_v2.2.md), and the version history is in [`CHANGELOG.md`](CHANGELOG.md).

## Intended use

PRAMANA is a research prototype for triaging state-level yield records for human review in statistical offices. REVIEW is a valid outcome. It does not replace official estimates, and it is not a validated real-world anomaly detector.

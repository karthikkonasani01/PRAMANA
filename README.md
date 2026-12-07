# PRAMANA

**Multi-agent agronomic verification for reliable crop-yield prediction**

PRAMANA predicts the yield of a crop for an Indian state, season and year, and checks whether that prediction, or a yield value someone submits, can be trusted. Every check returns **ACCEPT**, **REVIEW** or **FLAG**, with the evidence behind the decision.

Final-year B.Tech (CSE) project, Prasad V. Potluri Siddhartha Institute of Technology, Vijayawada.
Team: Konasani Karthik, Ayesha Farheen, Kumbha Sirisha. Guide: Mr. Vinay Kumar.

## How it works

```
 record (state, crop, season, year) + optional submitted yield
            │
            ▼
 M6-H predictor ──► conformal 80% interval
            │
            ▼
 four agents: Historical · Crop Requirement · Weather · Soil
            │
            ▼
 calibrated risk model + vetoes ──► ACCEPT / REVIEW / FLAG
```

1. **Predictor (M6-H):** the average of the last three official yields, corrected by a ridge regression on recent trends.
2. **Interval:** a conformal 80% range around the prediction, scaled by how variable that series has been.
3. **Agents:** check the value against past yields, crop limits (FAO ECOCROP), rainfall (IMD) and soil tests. A clearly impossible value is vetoed.
4. **Decision:** a calibrated model estimates the chance of a >30% error. High risk or a veto gives FLAG, low risk with enough evidence gives ACCEPT, and anything else goes to REVIEW for a person to check.

Details: [`docs/MODEL_SPECIFICATION.md`](docs/MODEL_SPECIFICATION.md).

## Results

| Test | Records | Result |
|---|---|---|
| Prediction, 2018–2022 | 1,020 | R² 96.6%, MAPE 11.3%; interval covers 86.1% |
| Entry errors injected, 2018–2022 | 914 | 88.3% flagged, 0.2% accepted |
| Verifying predictions, 2018–2022 | 1,020 | AUROC 73.5%; 52% of unreliable predictions still accepted |
| New data, 2023–2025 | 132 | MAPE 11.2%, AUROC 79.6%; 91% of entry errors flagged |

It catches entry errors well, but it cannot predict sudden yield shocks from history and weather alone. Full results: [`docs/RESULTS.md`](docs/RESULTS.md). Limitations: [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md).

## Run it

Requires Python 3.11.

```bash
git clone https://github.com/karthikkonasani01/PRAMANA.git
cd PRAMANA
python -m venv .venv
.venv\Scripts\activate                 # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements-lock.txt
uvicorn pramana.api.app:app
```

Open http://127.0.0.1:8000 to check a record in the web app, or http://127.0.0.1:8000/docs for the API.

Run the tests with `pytest -q`.

## Project structure

```
pramana/      source code: data, predictor, agents, verification engine, API
models/       trained model (pramana_v23.joblib)
configs/      crop requirements, engine settings, states and seasons
data/         processed dataset and raw sources (see data/raw/SOURCES.md)
frontend/     web app
dashboard/    simple dashboard (/classic)
reports/      result tables used by the web app and tests
tests/        automated tests
docs/         model specification, results, limitations
```

## Data

Crop statistics come from the Directorate of Economics and Statistics, Government of India, and rainfall from the India Meteorological Department. Sources and checksums are in [`data/raw/SOURCES.md`](data/raw/SOURCES.md).

The full development history (earlier versions, experiments and the research paper) is kept in the Git history and tags, for example the tag `paper-final-faculty-review`.

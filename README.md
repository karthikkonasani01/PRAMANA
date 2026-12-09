# PRAMANA

**Multi-agent agronomic verification for reliable crop-yield prediction**

PRAMANA predicts the yield of a crop for an Indian state, season and year, and checks whether that prediction, or a yield value someone submits, can be trusted. Every check returns **ACCEPT**, **REVIEW** or **FLAG**, with the evidence behind the decision.

Final-year B.Tech (CSE) project, Prasad V. Potluri Siddhartha Institute of Technology, Vijayawada.
Team: Konasani Karthik, Ayesha Farheen, Kumbha Sirisha. Guide: Dr. B. Vinay Kumar.

**Live app: https://pramana-b0nr.onrender.com** (API reference: [/docs](https://pramana-b0nr.onrender.com/docs)). It runs on a free plan, so if nobody has used it for 15 minutes the first page load takes about a minute.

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

## Web application

The web app lets you pick any official state record (1998–2025), check either the model's prediction or a reported yield, and see the decision with the evidence from each agent. Every check is stored in the database.

- **Interface:** `frontend/` (plain HTML, CSS and JavaScript)
- **API:** `pramana/web/app.py` (FastAPI; interactive reference at `/docs`)
- **Model:** `pramana/web/service.py` runs the frozen v2.3 model live on each request. The Historical agent only sees records from years before the checked year, as in the evaluation. A test confirms that the app gives exactly the paper's 1,020 decisions for 2018–2022.
- **Database:** `pramana/web/db.py`. It holds the official records, the district records and every check. SQLite is used by default; set `DATABASE_URL` to a PostgreSQL connection string to keep saved checks permanently.

Main API routes: `GET /api/health`, `GET /api/options`, `GET /api/series`, `POST /api/check`, `GET /api/checks`, `GET /api/checks/{id}`, `GET /api/examples`.

### Run it on your computer

Requires Python 3.11.

```bash
git clone https://github.com/karthikkonasani01/PRAMANA.git
cd PRAMANA
python -m venv .venv
.venv\Scripts\activate                 # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements-lock.txt
uvicorn pramana.web.app:app
```

Open http://127.0.0.1:8000. Run the tests with `pytest -q`.

### Put it online

See [`DEPLOY.md`](DEPLOY.md). The repository includes a `Dockerfile` and a Render blueprint (`render.yaml`), so it can be hosted from GitHub in a few clicks.

## Project structure

```
pramana/      source code: data, predictor, agents, verification engine; pramana/web is the web app
frontend/     web interface
models/       trained model (pramana_v23.joblib)
configs/      crop requirements, engine settings, states and seasons
data/app/     reference data loaded into the database (official records 1997-2025, district records)
data/         processed dataset and raw sources (see data/raw/SOURCES.md)
reports/      result tables used by the tests
tests/        automated tests
docs/         model specification, results, limitations
```

## Data

Crop statistics come from the Directorate of Economics and Statistics and the UPAg portal (2023–2025), Government of India, and rainfall from the India Meteorological Department. `data/app/` was built with `scripts/build_app_data.py`, which needs the full research data kept in the project history. Sources and checksums are in [`data/raw/SOURCES.md`](data/raw/SOURCES.md).

The full development history (earlier versions, experiments and the research paper) is kept in the Git history and tags, for example the tag `paper-final-faculty-review`.

"""PRAMANA demo API + dashboard server.

Run:   uvicorn pramana.api.app:app --reload        (from the project folder)
Open:  http://127.0.0.1:8000

Endpoints
  GET  /                 the PRAMANA web app (frontend/)       GET /classic   the original one-page dashboard
  GET  /api/runs         saved checks (History)                GET /api/runs/{id}  one saved check
  GET  /api/provenance   model / config / data fingerprints
  GET  /api/meta         crops, states, seasons, years, which combinations exist, engine settings
  GET  /api/case         inputs for one crop/state/season/year (+ actual yield when known)
  POST /api/verify       verify a case -> decision, consistency score, agent evidence
  GET  /api/presets      ready-made demo cases (normal and contradictory)
  GET  /api/results      headline evaluation numbers (from reports/tables)
  GET  /figures/{name}   report figures
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import uuid
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from pramana import config as C
from pramana.pipeline import Pramana

app = FastAPI(title="PRAMANA", version="1.0.0",
              description="Multi-agent agronomic verification of crop-yield predictions")

DASHBOARD = C.ROOT / "dashboard" / "index.html"
FRONTEND = C.ROOT / "frontend"
RUNS_DIR = Path(os.environ.get("PRAMANA_RUNS_DIR", C.ROOT / "runs"))
if FRONTEND.exists():
    app.mount("/app", StaticFiles(directory=FRONTEND), name="app")


class VerifyRequest(BaseModel):
    crop: str
    state: str
    season: str
    year: int
    candidate_yield: Optional[float] = Field(None, description="Yield to verify (t/ha). Empty = use the model prediction.")
    rain_season_mm: Optional[float] = None
    rain_annual_mm: Optional[float] = None
    rain_normal_mm: Optional[float] = None
    nasa_prec_season: Optional[float] = None
    t2m: Optional[float] = None
    t2m_annual: Optional[float] = None
    tmax: Optional[float] = None
    tmin_winter: Optional[float] = None
    rh: Optional[float] = None
    srad: Optional[float] = None
    gwr: Optional[float] = None
    soil_ph: Optional[float] = None
    soil_oc_pct: Optional[float] = None
    soil_n_g_kg: Optional[float] = None
    soil_clay_pct: Optional[float] = None
    soil_sand_pct: Optional[float] = None
    soil_cec: Optional[float] = None
    pesticides_national_t: Optional[float] = None
    avail_N_kg_ha: Optional[float] = None
    avail_P_kg_ha: Optional[float] = None
    avail_K_kg_ha: Optional[float] = None
    soil_source: Optional[str] = Field(None, description="'field_test' if the soil values come from a soil test")
    save: bool = Field(True, description="Store this check in History")


MODEL_FILE = next(f for f in ("pramana_v23.joblib", "pramana_v22.joblib", "pramana_v2.joblib", "pramana.joblib") if (C.MODELS_DIR / f).exists()) \
    if any((C.MODELS_DIR / f).exists() for f in ("pramana_v23.joblib", "pramana_v22.joblib", "pramana_v2.joblib", "pramana.joblib")) else "pramana_v23.joblib"


@lru_cache(maxsize=1)
def model() -> Pramana:
    """The deployed system: PRAMANA v2.1 (models/pramana_v2.joblib) if built, else the v1 model."""
    path = C.MODELS_DIR / MODEL_FILE
    if not path.exists():
        raise RuntimeError(f"models/{MODEL_FILE} not found - run `python run_all.py` first.")
    return Pramana.load(path)


@lru_cache(maxsize=1)
def districts() -> pd.DataFrame:
    from pramana.data.district import load_district
    return load_district()


def district_record(crop: str, state: str, season: str, year: int, record: pd.DataFrame) -> dict | None:
    """What the districts reported for this record (shown beside the decision; not used by it)."""
    g = districts()
    g = g[(g.crop == crop) & (g.state == state) & (g.season == season)]
    now = g[g.year == year]
    if now.empty:
        return None
    past = g[(g.year < year) & (g.year >= year - 5)].groupby("district").yield_t_ha.median()
    rows = [{"district": r.district.title(), "area_ha": float(r.area_ha), "yield_t_ha": float(r.yield_t_ha),
             "normal_t_ha": float(past[r.district]) if r.district in past.index else None}
            for r in now.sort_values("area_ha", ascending=False).itertuples()]
    rec = record.iloc[0] if len(record) else None
    return {"category": rec["record_category"] if rec is not None and "record_category" in rec else None,
            "issue": rec["record_issue"] if rec is not None and "record_issue" in rec else "",
            "n_districts": len(rows), "districts": rows[:12]}


@lru_cache(maxsize=1)
def data() -> pd.DataFrame:
    return pd.read_csv(C.INTEGRATED)


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if (math.isnan(o) or math.isinf(o)) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


# ----------------------------------------------------------------------------- pages
@app.get("/", include_in_schema=False)
def home():
    return FileResponse(FRONTEND / "index.html" if (FRONTEND / "index.html").exists() else DASHBOARD)


@app.get("/classic", include_in_schema=False)
def classic():
    return FileResponse(DASHBOARD)


@app.get("/figures/{name}", include_in_schema=False)
def figure(name: str):
    p = (C.FIGURES / name).resolve()
    if p.parent != C.FIGURES.resolve() or not p.exists():
        raise HTTPException(404, "figure not found")
    return FileResponse(p)


# ----------------------------------------------------------------------------- API
@app.get("/api/meta")
def meta():
    d = data()
    combos = {}
    for (s, c), g in d.groupby(["state", "crop"]):
        combos.setdefault(s, {})[c] = sorted(g["season"].unique().tolist())
    pr = model()
    cfg = C.crop_config()["crops"]
    return _clean({
        "crops": sorted(d["crop"].unique().tolist()),
        "states": sorted(d["state"].unique().tolist()),
        "seasons": ["Kharif", "Rabi", "Summer", "Autumn", "Winter", "Whole Year"],
        "years": sorted(d["year"].unique().tolist()),
        "combos": combos,
        "weights": pr.engine.s.weights,
        "accept_threshold": pr.engine.s.accept_threshold,
        "flag_threshold": pr.engine.s.flag_threshold,
        "ceilings": {c: v["yield_ceiling_t_ha"] for c, v in cfg.items()},
        "splits": C.states_config()["split"],
        "state_locations": state_locations(),
    })


def state_locations() -> dict:
    """Mean of each state's weather/soil sampling points (pramana/data/sampling_points.py), for the globe."""
    from pramana.data.sampling_points import POINTS
    out = {}
    for st, lat, lon, _, _ in POINTS:
        out.setdefault(st, []).append((lat, lon))
    return {k: {"lat": float(np.mean([p[0] for p in v])), "lon": float(np.mean([p[1] for p in v]))} for k, v in out.items()}


def _sha(path: Path, n: int = 12) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:n] if path.exists() else None


@lru_cache(maxsize=1)
def provenance_info() -> dict:
    import sklearn
    cfg = b"".join((C.CONFIG_DIR / f).read_bytes() for f in sorted(os.listdir(C.CONFIG_DIR)) if f.endswith(".yaml"))
    pr = model()
    v23 = getattr(pr, "engine_v23", None)
    v22 = getattr(pr, "engine_v22", None)
    if v23 is not None:
        return {"model_file": f"models/{MODEL_FILE}", "model_sha256": _sha(C.MODELS_DIR / MODEL_FILE),
                "model_version": "2.3",
                "predictor": "M6-H (unchanged from v2.2): 3-year mean x ridge correction on history dynamics, trained "
                             "1997-2015; normalised conformal 80% interval from 2013-2017 forecast errors",
                "config_sha256": hashlib.sha256(cfg).hexdigest()[:12],
                "dataset_sha256": _sha(C.ROOT / "data" / "processed" / "panel_v22_dev_1997_2017.csv.gz"),
                "raw_data": "reports/DATASET_MANIFEST.csv; FINAL_DATASET_VERIFICATION.md",
                "thresholds": {"accept_risk_at_most": v23.s.tau_accept, "flag_risk_at_least": v23.s.tau_flag,
                               "claim_flag_beyond_interval_half_widths": v22.s.z_flag},
                "acs_weights": pr.engine.s.weights,
                "calibrated_on": "risk model: rolling-origin cases 2004-2017; Platt calibration and thresholds: "
                                 "forward-chained out-of-fold cases 2014-2017 (claims: v2.2 settings)",
                "freeze": "FREEZE_v23.json",
                "data_caveats": ["The v2.3 risk model uses no weather input, so missing rainfall cannot lower the risk",
                                 "NASA POWER and SoilGrids are excluded (provenance could not be verified)",
                                 "IMD rainfall is available to 2017 only"],
                "python": platform.python_version(), "scikit_learn": sklearn.__version__,
                "deterministic": "seeded linear models and fixed rules: the same inputs always give the same decision"}
    if v22 is not None:
        return {"model_file": f"models/{MODEL_FILE}", "model_sha256": _sha(C.MODELS_DIR / MODEL_FILE),
                "model_version": getattr(pr, "version", "2.2"),
                "predictor": "M6-H: 3-year mean x ridge correction on history dynamics (no weather or soil inputs), "
                             "trained 1997-2015; normalised conformal 80% interval from 2013-2017 forecast errors",
                "config_sha256": hashlib.sha256(cfg).hexdigest()[:12],
                "dataset_sha256": _sha(C.ROOT / "data" / "processed" / "panel_v22_dev_1997_2017.csv.gz"),
                "raw_data": "reports/DATASET_MANIFEST.csv; FINAL_DATASET_VERIFICATION.md",
                "thresholds": {"accept_risk_at_most": v22.s.tau_accept, "flag_risk_at_least": v22.s.tau_flag,
                               "claim_flag_beyond_interval_half_widths": v22.s.z_flag},
                "acs_weights": pr.engine.s.weights,
                "calibrated_on": "rolling-origin out-of-fold cases 2004-2017 (verified inputs only)",
                "freeze": "FREEZE_v22.json (SHA-256 of models, configuration and scripts before the 2018-2022 test)",
                "data_caveats": ["NASA POWER and SoilGrids are EXCLUDED from v2.2 (provenance could not be verified)",
                                 "IMD rainfall is available to 2017 only; later seasons have rainfall marked missing"],
                "python": platform.python_version(), "scikit_learn": sklearn.__version__,
                "deterministic": "seeded linear models and fixed rules: the same inputs always give the same decision"}
    v2 = getattr(pr, "engine_v2", None)
    return {"model_file": f"models/{MODEL_FILE}", "model_sha256": _sha(C.MODELS_DIR / MODEL_FILE),
            "model_version": getattr(pr, "version", "1.0"),
            "predictor": "M6 residual: 3-year mean x weather/soil/history correction (ridge), trained 1997-2009"
                         if v2 else "M5 HistGradientBoosting, trained 1997-2009",
            "config_sha256": hashlib.sha256(cfg).hexdigest()[:12],
            "dataset_sha256": _sha(C.INTEGRATED),
            "raw_data": "reports/DATASET_MANIFEST.csv (SHA-256 of every source file); provenance: reports/DATASET_PROVENANCE_REPORT.md",
            "thresholds": ({"accept_risk_at_most": v2.s.tau_accept, "flag_risk_at_least": v2.s.tau_flag} if v2 else
                           {"accept": pr.engine.s.accept_threshold, "flag": pr.engine.s.flag_threshold}),
            "acs_weights": pr.engine.s.weights,
            "calibrated_on": "rolling-origin out-of-fold cases 2004-2011" if v2 else "validation years 2010-2011",
            "data_caveats": ["SoilGrids values: provenance UNVERIFIED (see DATASET_AUTHENTICITY_REPORT)",
                             "NASA POWER values: not independently re-fetched (API unreachable from the build environment)"],
            "python": platform.python_version(), "scikit_learn": sklearn.__version__,
            "deterministic": "rule-based engine, seeded models: the same inputs always give the same decision"}


@app.get("/api/provenance")
def provenance():
    return _clean(provenance_info())



@app.get("/api/case")
def case(crop: str, state: str, season: str, year: int):
    pr = model()
    filled = pr.complete_case({"crop": crop, "state": state, "season": season, "year": year})
    d = data()
    m = d[(d.crop == crop) & (d.state == state) & (d.season == season) & (d.year == year)]
    actual = float(m["yield_t_ha"].iloc[0]) if len(m) else None
    split = str(m["split"].iloc[0]) if len(m) else None
    return _clean({"inputs": filled, "actual_yield_t_ha": actual, "split": split, "record_exists": bool(len(m))})


@app.post("/api/verify")
def verify(req: VerifyRequest):
    pr = model()
    if req.crop not in C.crop_config()["crops"]:
        raise HTTPException(422, f"Unknown crop '{req.crop}'.")
    inp = {k: v for k, v in req.model_dump().items() if v is not None and k != "save"}
    out = pr.verify_case(inp)
    d = data()
    m = d[(d.crop == req.crop) & (d.state == req.state) & (d.season == req.season) & (d.year == req.year)]
    out["actual_yield_t_ha"] = float(m["yield_t_ha"].iloc[0]) if len(m) else None
    out["crop_ceiling_t_ha"] = C.crop_config()["crops"][req.crop]["yield_ceiling_t_ha"]
    out["district_record"] = district_record(req.crop, req.state, req.season, req.year, m)
    out["thresholds"] = {"accept": pr.engine.s.accept_threshold, "flag": pr.engine.s.flag_threshold}
    out["weights"] = pr.engine.s.weights
    case_full = pr.complete_case({k: v for k, v in inp.items() if k not in ("candidate_yield", "save")})
    out["what_moved"] = pr.explain_prediction(case_full)
    out["provenance"] = provenance_info()
    out = _clean(out)
    if req.save:
        out["run_id"], out["created_at"] = save_run(req, out)
    return JSONResponse(out)


# ---------------------------------------------------------------- History (saved checks)
def save_run(req: "VerifyRequest", out: dict) -> tuple[str, str]:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    rid = uuid.uuid4().hex[:12]
    created = datetime.now(timezone.utc).isoformat(timespec="seconds")
    out = {**out, "run_id": rid, "created_at": created, "request": req.model_dump(exclude_none=True)}
    (RUNS_DIR / f"{rid}.json").write_text(json.dumps(out), encoding="utf-8")
    summary = {"run_id": rid, "created_at": created, "crop": req.crop, "state": req.state, "season": req.season,
               "year": req.year, "decision": out["decision"], "acs": out["agronomic_consistency_score"],
               "candidate_t_ha": out["candidate_yield_t_ha"], "model_t_ha": out["model_prediction_t_ha"],
               "candidate_source": out["candidate_source"], "reported_t_ha": out.get("actual_yield_t_ha"),
               "edited_inputs": sorted(k for k in req.model_dump(exclude_none=True)
                                       if k not in ("crop", "state", "season", "year", "save")),
               "total_ms": out.get("timings_ms", {}).get("total")}
    with (RUNS_DIR / "index.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(summary) + "\n")
    return rid, created


@app.get("/api/runs")
def runs(decision: Optional[str] = None, crop: Optional[str] = None, state: Optional[str] = None,
         sort: str = "newest", limit: int = 200):
    idx = RUNS_DIR / "index.jsonl"
    rows = [json.loads(l) for l in idx.read_text(encoding="utf-8").splitlines() if l.strip()] if idx.exists() else []
    if decision:
        rows = [r for r in rows if r["decision"] == decision]
    if crop:
        rows = [r for r in rows if r["crop"] == crop]
    if state:
        rows = [r for r in rows if r["state"] == state]
    rows.sort(key=lambda r: r["created_at"], reverse=(sort != "oldest"))
    return rows[:limit]


@app.get("/api/runs/{run_id}")
def run(run_id: str):
    if not run_id.isalnum():
        raise HTTPException(404, "run not found")
    p = RUNS_DIR / f"{run_id}.json"
    if not p.exists():
        raise HTTPException(404, "run not found")
    return JSONResponse(json.loads(p.read_text(encoding="utf-8")))



PRESETS = [
    {"id": "normal", "label": "A normal prediction", "note": "Kharif rice in Punjab, 2012, with the model's own prediction.",
     "request": {"crop": "Rice", "state": "Punjab", "season": "Kharif", "year": 2012}},
    {"id": "unit_error", "label": "Unit mix-up", "note": "Punjab wheat 2013 with the prediction typed in quintal/ha (10x too high).",
     "request": {"crop": "Wheat", "state": "Punjab", "season": "Rabi", "year": 2013, "candidate_yield": 44.8}},
    {"id": "season", "label": "Wheat in Kharif", "note": "Wheat declared in the monsoon season, so it gets monsoon weather.",
     "request": {"crop": "Wheat", "state": "Punjab", "season": "Kharif", "year": 2013}},
    {"id": "drought_ok", "label": "Low yield in a drought", "note": "Uttar Pradesh sorghum, 2014 (monsoon 45% below normal), with the model's own prediction: the Weather agent's drought evidence explains a yield below trend.",
     "request": {"crop": "Sorghum", "state": "Uttar Pradesh", "season": "Kharif", "year": 2014}},
    {"id": "drought", "label": "Bumper claim in a drought", "note": "Uttar Pradesh sorghum, 2014: monsoon 45% below normal, yet 1.6 t/ha is claimed.",
     "request": {"crop": "Sorghum", "state": "Uttar Pradesh", "season": "Kharif", "year": 2014, "candidate_yield": 1.6}},
    {"id": "soil", "label": "Impossible soil test", "note": "Potato in Uttar Pradesh with a soil test reading pH 10.8.",
     "request": {"crop": "Potato", "state": "Uttar Pradesh", "season": "Rabi", "year": 2013, "soil_ph": 10.8, "soil_source": "field_test"}},
    {"id": "district", "label": "An estimate, not a harvest", "note": "Andhra Pradesh cassava 2012 as published (18.41 t/ha): every district reports the same yield.",
     "request": {"crop": "Cassava", "state": "Andhra Pradesh", "season": "Kharif", "year": 2012, "candidate_yield": 18.414}},
    {"id": "audit", "label": "Check a published figure", "note": "Odisha summer rice 2012 as published: 0.11 t/ha on 7.96 million ha.",
     "request": {"crop": "Rice", "state": "Odisha", "season": "Summer", "year": 2012, "candidate_yield": 0.109}},
]


@app.get("/api/presets")
def presets():
    return PRESETS


@app.get("/api/results")
def results():
    t = C.TABLES
    out = {}
    for key, fname in [("by_scenario", "stage6_pramana_by_scenario.csv"), ("fair", "stage6_methods_fair_comparison.csv"),
                       ("contradictions", "stage6_contradiction_types.csv"), ("prediction", "stage6_prediction_quality.csv"),
                       ("reproduction", "stage1_protocol_summary.csv"), ("models", "stage3_prediction_metrics.csv"),
                       ("trusted", "stage6_trusted_records.csv"),
                       ("v2_models_benchmark", "p3_benchmark_metrics.csv"), ("v2_validation", "p6_benchmark_headline.csv"),
                       ("v2_untouched_prediction", "p7_untouched_prediction_metrics.csv"),
                       ("v2_untouched_verification", "p7_untouched_verification_metrics.csv"),
                       ("v2_untouched_claims", "p7_untouched_claims.csv")]:
        p = t / fname
        if p.exists():
            out[key] = pd.read_csv(p).replace({np.nan: None}).to_dict("records")
    for key, fname in (("v2_untouched_summary", "p7_untouched_summary.json"), ("v2_calibration", "p5_calibration_summary.json")):
        if (t / fname).exists():
            out[key] = json.loads((t / fname).read_text())
    facts = t / "stage1_facts.json"
    if facts.exists():
        out["stage1_facts"] = json.loads(facts.read_text())
    return _clean(out)

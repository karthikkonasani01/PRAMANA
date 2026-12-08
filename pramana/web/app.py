"""PRAMANA web application.

Run locally:   uvicorn pramana.web.app:app            then open http://127.0.0.1:8000
API reference: http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import threading
import time
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from pramana import config as C

from .db import Database
from .service import VerificationService

FRONTEND = C.ROOT / "frontend"
STATE: dict = {}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    t0 = time.perf_counter()
    db = Database()
    db.setup()
    STATE["db"] = db
    STATE["service"] = VerificationService(db)
    STATE["started_in_s"] = round(time.perf_counter() - t0, 2)
    threading.Thread(target=STATE["service"].warm_up, daemon=True).start()
    yield
    db.engine.dispose()


app = FastAPI(title="PRAMANA API", version="2.3",
              description="Verify state-level crop-yield predictions and reported yields with the PRAMANA v2.3 model.",
              lifespan=lifespan)
app.mount("/static", StaticFiles(directory=FRONTEND), name="static")


def db() -> Database:
    return STATE["db"]


def service() -> VerificationService:
    return STATE["service"]


class CheckRequest(BaseModel):
    state: str = Field(..., examples=["Punjab"])
    crop: str = Field(..., examples=["Wheat"])
    season: str = Field(..., examples=["Rabi"])
    year: int = Field(..., ge=1998, le=2030, examples=[2020], description="First year of the agricultural year")
    submitted_yield: Optional[float] = Field(None, gt=0, lt=200, description="Reported yield to verify, in t/ha. "
                                             "Leave empty to verify the model's own prediction.")
    save: bool = Field(True, description="Store the check in the database")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(FRONTEND / "index.html")


@app.get("/api/health", tags=["system"])
def health():
    svc = service()
    return {"status": "ok", "model_version": svc.version, "database": db().stats(),
            "startup_seconds": STATE.get("started_in_s")}


@app.get("/api/options", tags=["data"])
def options():
    """States, crops, seasons and the years available for every series."""
    return service().options()


@app.get("/api/series", tags=["data"])
def series(state: str, crop: str, season: str):
    """Official yields of one state, crop and season, read from the database."""
    rows = db().series(state, crop, season)
    if not rows:
        raise HTTPException(404, "No records for this state, crop and season.")
    return rows


@app.post("/api/check", tags=["verification"])
def check(req: CheckRequest):
    """Run the PRAMANA v2.3 model on one record and return the decision with its evidence."""
    t0 = time.perf_counter()
    try:
        out = service().check(req.state, req.crop, req.season, req.year, req.submitted_yield)
    except KeyError as e:
        raise HTTPException(404, str(e.args[0]))
    out["series"] = db().series(req.state, req.crop, req.season)
    out["elapsed_ms"] = round(1000 * (time.perf_counter() - t0), 1)
    if req.save:
        out["check_id"], out["created_at"] = db().save_check({k: v for k, v in out.items() if k != "series"})
    return out


@app.get("/api/checks", tags=["history"])
def recent_checks(limit: int = Query(20, ge=1, le=200)):
    """Most recent checks stored in the database."""
    return db().recent_checks(limit)


@app.get("/api/checks/{check_id}", tags=["history"])
def get_check(check_id: int):
    out = db().get_check(check_id)
    if out is None:
        raise HTTPException(404, "Check not found.")
    r = out["record"]
    out["series"] = db().series(r["state"], r["crop"], r["season"])
    return out


@app.get("/api/examples", tags=["data"])
def examples():
    """Ready-made checks that show each kind of decision."""
    def official(state, crop, season, year):
        rec = db().record(state, crop, season, year)
        return float(rec["yield_t_ha"].iloc[0]) if len(rec) else None

    ex = [
        {"title": "A typical record", "note": "Model prediction for Punjab wheat, 2020-21",
         "request": {"state": "Punjab", "crop": "Wheat", "season": "Rabi", "year": 2020}},
        {"title": "A typing error", "note": "Punjab wheat 2020-21 reported with the decimal point in the wrong place",
         "request": {"state": "Punjab", "crop": "Wheat", "season": "Rabi", "year": 2020},
         "multiply_official": 10},
        {"title": "A correct official figure", "note": "Andhra Pradesh rabi rice 2019-20, official yield as reported",
         "request": {"state": "Andhra Pradesh", "crop": "Rice", "season": "Rabi", "year": 2019},
         "multiply_official": 1},
        {"title": "A risky prediction", "note": "Tripura kharif rice 2018-19: the model's estimate is likely to be far off",
         "request": {"state": "Tripura", "crop": "Rice", "season": "Kharif", "year": 2018}},
        {"title": "New data, 2023-24", "note": "Andhra Pradesh kharif rice from the independent test",
         "request": {"state": "Andhra Pradesh", "crop": "Rice", "season": "Kharif", "year": 2023}},
    ]
    out = []
    for e in ex:
        req = dict(e["request"])
        if "multiply_official" in e:
            v = official(**req)
            if v is None:
                continue
            req["submitted_yield"] = round(v * e["multiply_official"], 2)
        out.append({"title": e["title"], "note": e["note"], "request": req})
    return out

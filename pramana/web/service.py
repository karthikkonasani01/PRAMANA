"""Verification service: runs the frozen PRAMANA v2.3 model on records read from the database.

For a record of year Y the Historical agent sees official records of years <= Y-1 only, exactly as in the
evaluation scripts that produced the published results. A check without a submitted value verifies the
model's own prediction; a check with a submitted value verifies that value (the documented claim rule).
"""
from __future__ import annotations

import math
import threading
from collections import OrderedDict
from functools import lru_cache

import numpy as np
import pandas as pd

from pramana import config as C
from pramana.agents import HistoricalEvidenceAgent
from pramana.data.panel import NASA_COLS, SOIL_COLS
from pramana.serialization import load_model

from .db import Database

MODEL_FILE = C.MODELS_DIR / "pramana_v23.joblib"
UNUSED_COLS = NASA_COLS + SOIL_COLS + ["pesticides_national_t"]   # not used by the final system; kept empty
PERIODS = {
    "training": "Training years (the predictor was fitted on 1997-2015)",
    "development": "Development years (used to build the verifier)",
    "test": "Test years 2018-2022 (predictor untouched before testing)",
    "independent": "Independent years 2023-2025 (pre-registered test)",
}
AGENT_NAMES = {"historical": "Historical evidence", "crop_requirement": "Crop requirement",
               "weather": "Weather", "soil": "Soil"}
SEVERITY_ORDER = {"CRITICAL": 0, "WARNING": 1, "INFO": 2, "OK": 3}
PLAIN = {
    "ACCEPT": "The value is consistent with the evidence and a large error is unlikely.",
    "REVIEW": "The evidence is not clear enough to decide. A person should check this value before it is used.",
    "FLAG": "The evidence contradicts this value or a large error is likely. Do not use it without correction.",
}


def _num(v):
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) or math.isinf(f) else round(f, 4)


def _wording(message: str, submitted: bool) -> str:
    """The agents call the value under test 'predicted'; for a reported yield say so."""
    if not submitted:
        return message
    for a, b in (("Predicted ", "Reported "), ("predicted yield", "reported yield"), (" predicted ", " reported ")):
        message = message.replace(a, b)
    return message


class VerificationService:
    def __init__(self, db: Database):
        self.db = db
        self.model = load_model(MODEL_FILE)
        self.records = self._prepare(db.table("records"))
        self.districts = db.table("districts")
        self._agents: OrderedDict[int, HistoricalEvidenceAgent] = OrderedDict()
        self._lock = threading.Lock()
        self.version = getattr(self.model, "version", "2.3")

    @staticmethod
    def _prepare(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        for c in UNUSED_COLS:
            df[c] = np.nan
        df["year"] = df["year"].astype(int)
        return df

    # ------------------------------------------------------------------ options for the form
    @lru_cache(maxsize=1)
    def options(self) -> dict:
        r = self.records[self.records.year >= 1998]
        combos = (r.groupby(["state", "crop", "season"])["year"].apply(lambda s: sorted(int(y) for y in s))
                  .reset_index().rename(columns={"year": "years"}))
        return {
            "states": sorted(r.state.unique().tolist()),
            "crops": sorted(r.crop.unique().tolist()),
            "seasons": sorted(r.season.unique().tolist()),
            "series": combos.to_dict(orient="records"),
            "periods": PERIODS,
            "crop_ceilings": {c: v["yield_ceiling_t_ha"] for c, v in C.crop_config()["crops"].items()},
        }

    # ------------------------------------------------------------------ scoring
    MAX_AGENTS = 6          # each fitted Historical agent holds about 6 MB; keep memory low on small servers

    def _historical(self, year: int) -> HistoricalEvidenceAgent:
        """Historical agent that sees official records of years <= year-1 only (fitted in about 0.15 s)."""
        if year in self._agents:
            self._agents.move_to_end(year)
        else:
            self._agents[year] = HistoricalEvidenceAgent().fit(
                self.records[self.records.year <= year - 1], district=self.districts[self.districts.year <= year - 1])
            while len(self._agents) > self.MAX_AGENTS:
                self._agents.popitem(last=False)
        return self._agents[year]

    def score(self, te: pd.DataFrame, year: int, submitted: pd.Series | None = None, reports: bool = False):
        """Score records of one year. Returns (model predictions, agent table, decisions, agent reports)."""
        te = te.copy()
        te.index = range(len(te))
        with self._lock:
            pr = self.model
            pr.agents["historical"] = self._historical(year)
            pred = pr.candidates(te)
            cand = pred
            if submitted is not None:
                cand = pred.copy()
                cand["y_pred"] = submitted.to_numpy(dtype=float)
            res = pr.agent_table(te, cand=cand, keep_reports=reports)
            tab, reps = res if reports else (res, None)
            tab["interval_calibrated"] = cand["interval_calibrated"].astype(float).to_numpy()
            if submitted is not None:
                tab["candidate_is_claim"] = True
            sc = pr.engine_v23.score_table(tab)
        return pred, tab, sc, reps

    def warm_up(self, years=(2018, 2019, 2023, 2020)) -> None:
        """Fit the Historical agents for the example years in advance so that the first checks are fast."""
        for y in years:
            with self._lock:
                self._historical(int(y))

    def check(self, state: str, crop: str, season: str, year: int, submitted_yield: float | None = None) -> dict:
        row = self._prepare(self.db.record(state, crop, season, year))
        if row.empty:
            raise KeyError(f"No official record for {crop}, {season}, {state}, {year}.")
        sub = None if submitted_yield is None else pd.Series([float(submitted_yield)])
        pred, tab, sc, reps = self.score(row, year, submitted=sub, reports=True)
        prediction = pred.iloc[0]
        s, t, rec = sc.iloc[0], tab.iloc[0], row.iloc[0]
        evidence = []
        for key, rep in reps[0].items():
            items = [{"check": e.check.replace("_", " "), "severity": e.severity,
                      "message": _wording(e.message, submitted_yield is not None)}
                     for e in rep.evidence if e.message]
            items.sort(key=lambda e: SEVERITY_ORDER.get(e["severity"], 9))
            evidence.append({"agent": AGENT_NAMES.get(key, key), "key": key, "score": _num(rep.score),
                             "confidence": _num(rep.confidence), "items": items,
                             "note": None if items else "No data for this record, so this agent made no check."})
        risk = _num(s["risk"])
        decision = str(s["decision"])
        mode = "submitted" if submitted_yield is not None else "prediction"
        value = float(submitted_yield) if submitted_yield is not None else float(prediction["y_pred"])
        lo, hi = float(prediction["y_lo"]), float(prediction["y_hi"])
        official = _num(rec["yield_t_ha"])
        return {
            "record": {"state": state, "crop": crop, "season": season, "year": int(year),
                       "agricultural_year": f"{year}-{str(year + 1)[-2:]}", "official_yield": official,
                       "area_ha": _num(rec.get("area_ha")), "production_t": _num(rec.get("production_t")),
                       "source": rec.get("source"), "period": rec.get("period"),
                       "period_label": PERIODS.get(rec.get("period"), ""), "earlier_records": int(_num(rec.get("n_prev")) or 0)},
            "mode": mode,
            "submitted_yield": _num(submitted_yield),
            "checked_value": round(value, 4),
            "decision": decision,
            "summary": PLAIN[decision],
            "reason": str(s["decision_reason"]).replace(" (Part A veto)", "").replace("Part A ", ""),
            "veto": bool(s["veto"]),
            "risk": {"value": risk, "is_probability": bool(s["risk_is_calibrated_probability"]),
                     "label": str(s["risk_type"])},
            "prediction": {"yield": round(float(prediction["y_pred"]), 4), "low": round(lo, 4), "high": round(hi, 4),
                           "interval_calibrated": bool(prediction["interval_calibrated"]),
                           "position": None if not (hi > lo) else round(
                               abs(math.log(value / float(prediction["y_pred"]))) /
                               math.log(hi / float(prediction["y_pred"])), 3) if value > 0 else None},
            "official_error_pct": None if official is None or mode == "submitted" else
            round(100 * abs(float(prediction["y_pred"]) - official) / official, 2),
            "crop_ceiling": C.crop_config()["crops"][crop]["yield_ceiling_t_ha"],
            "sufficient_evidence": bool(s["sufficient_evidence"]),
            "evidence": evidence,
            "model_version": self.version,
        }

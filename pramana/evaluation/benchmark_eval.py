"""Shared helpers for evaluating verifiers on the frozen independent benchmark (scripts/10, scripts/11)."""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from pramana import config as C
from pramana.agents import HistoricalEvidenceAgent
from pramana.agents.base import CRITICAL, WARNING, is_missing
from pramana.engine import VerificationEngine
from pramana.engine.v2 import RISK_INPUTS
from pramana.evaluation.verifiers import AGENT_LIST

BENCH = C.ROOT / "data" / "benchmark"
WEATHER_IN = ["rain_season_mm", "rain_annual_mm", "rain_dep_pct", "t2m", "tmax", "tmin_winter", "rh", "srad", "gwr", "nasa_prec_season"]
SOIL_IN = ["soil_ph", "soil_oc_pct", "soil_n_g_kg", "soil_clay_pct", "soil_sand_pct", "soil_cec"]
HIST_IN = ["lag1_log", "mean3_log", "trend_log", "sd_log", "district_log"]
F_SCEN = {"no_weather": ({"weather"}, []), "no_soil": ({"soil"}, []), "no_history": ({"history"}, []),
          "no_crop_requirement": (set(), ["crop_requirement"]), "no_weather_no_soil": ({"weather", "soil"}, []),
          "history_only": ({"weather", "soil"}, ["crop_requirement"]),
          "no_evidence": ({"weather", "soil", "history"}, ["crop_requirement"])}


def empty_hist(pr):
    h = pr.reference_.iloc[:0]
    return HistoricalEvidenceAgent().fit(h[["crop", "state", "season", "year", "yield_t_ha"]], district=None)


def table_for(pr, rows: pd.DataFrame, cands: pd.DataFrame, inactive=(), hist_agent=None) -> pd.DataFrame:
    """Agent table for explicit rows/candidates with optional inactive agents and a replacement Historical agent."""
    active = [a for a in AGENT_LIST if a not in inactive]
    saved = pr.agents["historical"]
    if hist_agent is not None:
        pr.agents["historical"] = hist_agent
    try:
        out = []
        for idx in rows.index:
            case = pr._case(rows.loc[idx], cands.loc[idx])
            reps = pr.run_agents(case, active=active)
            row = VerificationEngine.table_row(reps, pr.yield_agent.u_model(case["rel_width"]), case["ood"])
            row["n_critical"] = sum(e.severity == CRITICAL for r in reps.values() for e in r.evidence)
            row["n_warning"] = sum(e.severity == WARNING for r in reps.values() for e in r.evidence)
            h = reps.get("historical")
            row["hist_abs_z"] = h.extras.get("anomaly_score_abs_z", np.nan) if h else np.nan
            row["hist_expected"] = h.extras.get("expected_yield_t_ha", np.nan) if h else np.nan
            row["weather_stress"] = reps["weather"].extras.get("stress_index", np.nan) if "weather" in reps else np.nan
            row["flags"] = ";".join(sorted({f for r in reps.values() for f in r.flags}))
            for c in RISK_INPUTS:
                v = case.get(c)
                row[f"in_{c}"] = v if isinstance(v, str) else (np.nan if is_missing(v) else float(v))
            out.append(row)
        t = pd.DataFrame(out, index=rows.index)
        return pd.concat([t, cands[["y_pred", "y_lo", "y_hi", "rel_width", "y_cf_normal"]]], axis=1), active
    finally:
        pr.agents["historical"] = saved


def pred_metrics(dec, risk, label, ape):
    rel, unrel = label == "reliable", label == "unreliable"
    acc, flag, rev = dec == "ACCEPT", dec == "FLAG", dec == "REVIEW"
    m = label != "borderline"
    tp = (flag & unrel).sum()
    prec, rec = tp / max(flag.sum(), 1), tp / max(unrel.sum(), 1)
    order = np.argsort(risk, kind="mergesort")
    return {"n": len(dec), "n_reliable": int(rel.sum()), "n_unreliable": int(unrel.sum()),
            "AUROC_pct": 100 * roc_auc_score(unrel[m], risk[m]) if unrel[m].any() and rel[m].any() and np.ptp(risk[m]) > 0 else np.nan,
            "accept_pct": 100 * acc.mean(), "review_pct": 100 * rev.mean(), "flag_pct": 100 * flag.mean(),
            "false_rejection_pct": 100 * flag[rel].mean() if rel.any() else np.nan,
            "false_acceptance_pct": 100 * acc[unrel].mean() if unrel.any() else np.nan,
            "unreliable_among_accepted_pct": 100 * unrel[acc].mean() if acc.any() else np.nan,
            "flag_precision_pct": 100 * prec if flag.any() else np.nan, "flag_recall_pct": 100 * rec if unrel.any() else np.nan,
            "flag_f1_pct": 100 * 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
            "MAPE_accepted_pct": 100 * ape[acc].mean() if acc.any() else np.nan, "MAPE_all_pct": 100 * ape.mean(),
            "AURC_MAPE_pct": float(100 * (np.cumsum(ape[order]) / np.arange(1, len(ape) + 1)).mean())}


def claim_metrics(dec):
    return {"n": len(dec), "flag_pct": 100 * np.mean(dec == "FLAG"), "not_accepted_pct": 100 * np.mean(dec != "ACCEPT"),
            "review_pct": 100 * np.mean(dec == "REVIEW"), "accept_pct": 100 * np.mean(dec == "ACCEPT")}




def load_benchmark(d: pd.DataFrame):
    """Return (benchmark, rows with overrides applied, candidate frame); checks the frozen SHA-256."""
    info = json.loads((BENCH / "FROZEN.json").read_text())
    sha = hashlib.sha256((BENCH / "independent_benchmark.csv").read_bytes()).hexdigest()
    assert sha == info["sha256"], "benchmark file changed after freezing"
    b = pd.read_csv(BENCH / "independent_benchmark.csv")
    key = ["state", "crop", "season", "year"]
    rows = b[key].merge(d, on=key, how="left", validate="many_to_one")
    rows.index = b.index
    assert rows["yield_t_ha"].notna().all(), "benchmark case without a dataset record"
    for i, ov in b["overrides"].items():
        for k, v in json.loads(ov).items():
            rows.at[i, k] = np.nan if v is None else v
    cands = b[[c for c in b.columns if c.startswith("cand_")]].rename(columns=lambda c: c[5:])
    return b, rows, cands

"""v2.2 Task 6 - sensitivity of the rule constants that drive Part A and the claim gate (development years 2014-2017).

Varied one at a time (defaults in brackets): Historical envelope upper factor [2.5] and lower factor [0.25], trend
|z| warning [3.5], sigma floor [0.06], crop yield-ceiling scale [1.0], minimum Historical confidence for "sufficient
evidence" [0.3], claim gate [on]. For each setting the Historical agent is re-run on the forward-chained evaluation
cases (model predictions, genuine official yields as claims, injected entry errors) and the v2.2 engine re-scored with
the thresholds of that year. The error-risk model is held fixed (its hist_abs_z input keeps the default sigma floor),
so the analysis isolates the rule constants. Output: reports/tables/v22/sensitivity_rules.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pramana import config as C  # noqa: E402
from pramana.agents import HistoricalEvidenceAgent  # noqa: E402
from pramana.agents.base import CRITICAL, WARNING  # noqa: E402
from pramana.data.panel import mask_unverified, panel_district  # noqa: E402
from pramana.engine.v22 import EngineV22, V22Settings  # noqa: E402

T = C.REPORTS / "tables" / "v22"
YEARS = range(2014, 2018)
SETTINGS = [("default", {})] + \
    [(f"envelope upper {v}", {"ENVELOPE_HI": v}) for v in (2.0, 3.0)] + \
    [(f"envelope lower {v}", {"ENVELOPE_LO": v}) for v in (0.2, 0.33)] + \
    [(f"trend |z| warning {v}", {"Z_WARN": v}) for v in (3.0, 4.0, 5.0)] + \
    [(f"sigma floor {v}", {"sigma_floor": v}) for v in (0.04, 0.10)] + \
    [(f"yield ceiling x{v}", {"ceiling": v}) for v in (0.9, 1.1)] + \
    [(f"min historical confidence {v}", {"min_conf": v}) for v in (0.2, 0.5)] + \
    [("claim gate off", {"claim_gate": False})]


def rerun(tab, agent):
    crit, warn, conf = [], [], []
    for r in tab.itertuples(index=False):
        case = {"crop": r.crop, "state": r.state, "season": r.season, "year": int(r.year), "y_pred": float(r.y_pred)}
        rep = agent.check(case)
        crit.append(any(e.severity == CRITICAL for e in rep.evidence))
        warn.append(any(e.severity == WARNING for e in rep.evidence))
        conf.append(rep.confidence)
    return np.array(crit), np.array(warn), np.array(conf)


def main():
    panel = mask_unverified(pd.read_csv(C.ROOT / "data" / "processed" / "panel_v22_dev_1997_2017.csv.gz"))
    dist = panel_district(2017)
    crops = C.crop_config()["crops"]
    sets = {k: pd.read_csv(T / f"eval_{k}.csv.gz", low_memory=False) for k in ("pred", "claims", "errs")}
    for k in sets:
        sets[k] = sets[k][sets[k].eval_year.isin(YEARS)].reset_index(drop=True)
        for c in [c for c in sets[k].columns if c.startswith(("crit_", "warn_"))]:
            sets[k][c] = sets[k][c].astype(str).str.lower().isin(["true", "1", "1.0"])
    out = []
    defaults = {a: getattr(HistoricalEvidenceAgent, a) for a in ("Z_WARN", "ENVELOPE_HI", "ENVELOPE_LO")}
    for name, cfg in SETTINGS:
        for a, v in defaults.items():
            setattr(HistoricalEvidenceAgent, a, cfg.get(a, v))
        res = {}
        for k, tab in sets.items():
            parts = []
            for Y in YEARS:
                sub = tab[tab.eval_year == Y].copy()
                hist = panel[panel.year <= Y - 1]
                ag = HistoricalEvidenceAgent(sigma_floor=cfg.get("sigma_floor", 0.06)).fit(hist, district=dist[dist.year <= Y - 1])
                ch, wh, cf = rerun(sub, ag)
                sub["crit_historical"], sub["warn_historical"], sub["c_historical"] = ch, wh, cf
                ceil = sub["crop"].map(lambda c: crops[c]["yield_ceiling_t_ha"]) * cfg.get("ceiling", 1.0)
                base_ceiling = sub["crop"].map(lambda c: crops[c]["yield_ceiling_t_ha"])
                other = sub["crit_crop_requirement"] & ~(sub["y_pred"] > base_ceiling)
                sub["crit_crop_requirement"] = other | (sub["y_pred"] > ceil)
                eng = EngineV22(_FixedRisk(sub["risk_3class"].to_numpy()),
                                V22Settings(tau_accept=float(sub.tau_accept.iloc[0]), tau_flag=float(sub.tau_flag_3c_elig.iloc[0]),
                                            z_flag=float(sub.z_flag.iloc[0]), min_hist_confidence=cfg.get("min_conf", 0.3),
                                            claim_gate=cfg.get("claim_gate", True), abstain_rule="no_history",
                                            claim_max_risk=True))
                sub["dec"] = eng.score_table(sub)["decision"].to_numpy()
                parts.append(sub)
            res[k] = pd.concat(parts)
        P = res["pred"]
        rel, unrel = P["ape"] <= 0.15, P["ape"] > 0.30
        acc = P["dec"] == "ACCEPT"
        out.append({"setting": name, "n_predictions": len(P),
                    "accept_pct": 100 * acc.mean(), "review_pct": 100 * (P["dec"] == "REVIEW").mean(),
                    "flag_pct": 100 * (P["dec"] == "FLAG").mean(),
                    "false_rejection_pct": 100 * ((P["dec"] == "FLAG") & rel).sum() / rel.sum(),
                    "flag_recall_pct": 100 * ((P["dec"] == "FLAG") & unrel).sum() / unrel.sum(),
                    "unreliable_among_accepted_pct": 100 * unrel[acc].mean(),
                    "genuine_claims_flag_pct": 100 * (res["claims"]["dec"] == "FLAG").mean(),
                    "genuine_claims_review_pct": 100 * (res["claims"]["dec"] == "REVIEW").mean(),
                    "entry_errors_accept_pct": 100 * (res["errs"]["dec"] == "ACCEPT").mean(),
                    "entry_errors_flag_pct": 100 * (res["errs"]["dec"] == "FLAG").mean()})
        print(out[-1], flush=True)
    for a, v in defaults.items():
        setattr(HistoricalEvidenceAgent, a, v)
    pd.DataFrame(out).to_csv(T / "sensitivity_rules.csv", index=False)


class _FixedRisk:
    def __init__(self, r):
        self.r = r

    def predict_risk(self, t):
        return self.r


if __name__ == "__main__":
    main()

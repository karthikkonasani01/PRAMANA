"""v2.2 development evidence: rolling-origin agent tables for target years 2004-2017 (verified inputs only).

For each Y: train <= Y-3; history (Historical agent) <= Y-1; interval pool = forecast errors of the 5 previous years.
Tables (reports/tables/v22/, gzip CSV):
  oof_cases        candidate = the v2.2 model prediction; label from the official yield (reliable <= 15% APE,
                   borderline 15-30%, unreliable > 30%)
  oof_entry_errors candidate = an official yield corrupted with the unit / entry-error typology (label data_error)
  oof_claims       candidate = the genuine official yield (label genuine_claim)
  oof_nohist       the same records with ALL local history removed (simulated new region, label as oof_cases)
  oof_loso         Y = 2012..2017: model refitted without the record's state (local history still available)
2018-2022 are never loaded.
"""
from __future__ import annotations

import copy
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pramana import config as C  # noqa: E402
from pramana.data.panel import mask_unverified, panel_district  # noqa: E402
from pramana.evaluation.entry_errors import TYPES, corrupt  # noqa: E402
from pramana.evaluation.temporal import check_fold, relabel, three_way_fold  # noqa: E402
from pramana.models.forecasters import refill_history  # noqa: E402
from pramana.models.yield_model import make_yield_model  # noqa: E402
from pramana.pipeline import Pramana  # noqa: E402

OUT = C.REPORTS / "tables" / "v22"
META = ["state", "crop", "season", "year", "yield_t_ha", "n_prev", "rain_missing", "record_category"]


def label(ape):
    return np.where(ape <= 0.15, "reliable", np.where(ape > 0.30, "unreliable", "borderline"))


def with_meta(te, tab):
    out = pd.concat([te[[c for c in META if c in te]], tab], axis=1)
    out["ape"] = (out["y_pred"] - out["yield_t_ha"]).abs() / out["yield_t_ha"]
    return out


def strip_history(te: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    x = te.copy()
    cm = np.log(train["yield_t_ha"]).groupby(train["crop"]).mean()
    for c in ("lag1_log", "mean3_log", "district_log", "trend_log"):
        x[c] = x["crop"].map(cm)
    x[["lag1_log_missing", "mean3_log_missing", "district_log_missing"]] = 1
    x["n_prev"], x["sd_log"] = 0, np.nan
    x["state"] = "Unseen region (" + x["state"] + ")"
    return x


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    panel = mask_unverified(pd.read_csv(C.ROOT / "data" / "processed" / "panel_v22_dev_1997_2017.csv.gz"))
    assert panel["year"].max() <= 2017
    dist = panel_district(2017)
    by_key = panel.set_index(["state", "season", "year", "crop"])["yield_t_ha"]
    rng = np.random.default_rng(2207)
    acc = {k: [] for k in ("cases", "entry_errors", "claims", "nohist", "loso")}
    for Y in range(2004, 2018):
        t0 = time.time()
        fold = three_way_fold(Y)
        dd = relabel(panel, fold)
        check_fold(dd, fold)
        dd = refill_history(dd, dd["split"] == "train")
        pr = Pramana("history_residual").fit(dd, district=dist[dist["year"] <= Y - 1])
        te = dd[dd.split == "test"]
        tr = dd[dd.split == "train"]
        cand = pr.candidates(te)
        c = with_meta(te, pr.agent_table(te, cand=cand))
        c["label"] = label(c["ape"])
        c["interval_calibrated"] = cand["interval_calibrated"].astype(float).to_numpy()
        acc["cases"].append(c)
        # genuine official yields as claims
        cl = cand.copy(); cl["y_pred"] = te["yield_t_ha"].to_numpy()
        g = with_meta(te, pr.agent_table(te, cand=cl)); g["label"] = "genuine_claim"
        acc["claims"].append(g)
        # injected entry errors
        keep, vals, kinds = [], [], []
        for k, (i, r) in enumerate(te.iloc[rng.permutation(len(te))].iterrows()):
            t = TYPES[k % len(TYPES)]
            v = corrupt(r, t, by_key, rng)
            if v is not None:
                keep.append(i); vals.append(v); kinds.append(t)
        ce = cand.loc[keep].copy(); ce["y_pred"] = vals
        e = with_meta(te.loc[keep], pr.agent_table(te.loc[keep], cand=ce))
        e["label"], e["error_type"] = "data_error", kinds
        acc["entry_errors"].append(e)
        # no local history (simulated new region)
        nh = strip_history(te, tr)
        cn = pr.candidates(nh)
        n = with_meta(nh, pr.agent_table(nh, cand=cn))
        n["label"] = label(n["ape"]); n["interval_calibrated"] = cn["interval_calibrated"].astype(float).to_numpy()
        acc["nohist"].append(n)
        # leave-one-state-out model (local history kept), 2012-2017
        if Y >= 2012:
            for s_name, te_s in te.groupby("state"):
                p2 = copy.copy(pr)
                p2.model = make_yield_model("history_residual").fit(tr[tr["state"] != s_name])
                p2.yield_agent = copy.copy(pr.yield_agent); p2.yield_agent.model = p2.model
                cs = p2.candidates(te_s)
                l = with_meta(te_s, p2.agent_table(te_s, cand=cs))
                l["label"] = label(l["ape"]); l["interval_calibrated"] = cs["interval_calibrated"].astype(float).to_numpy()
                acc["loso"].append(l)
        print(f"Y={Y}: {len(te)} cases {pd.Series(c['label']).value_counts().to_dict()} q={pr.yield_agent.q_:.3f} "
              f"pool={pr.yield_agent.pool_years_} {time.time() - t0:.0f}s", flush=True)
    for k, v in acc.items():
        pd.concat(v).to_csv(OUT / f"oof_{k}.csv.gz", index=False)
        print(k, sum(len(x) for x in v))


if __name__ == "__main__":
    main()

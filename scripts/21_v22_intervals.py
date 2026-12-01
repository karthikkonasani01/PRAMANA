"""v2.2 Task 3 - prediction-interval calibration, development years only.

1. Out-of-fold (OOF) predictions of the frozen v2.2 predictor M6-H (3-year mean x ridge on history dynamics,
   alpha=1000, shrink=1; scripts/20_v22_predictors.py) for target years 2004-2017, each from a model trained on
   years <= Y-3 (verified inputs only).
2. Conformal variants evaluated for target years 2008-2017. Every variant calibrates year Y ONLY on OOF residuals of
   earlier target years (genuine forecast residuals; no refitting on the calibration years):
     G2   global split conformal, previous 2 years              (sample size of the v2.1 calibration)
     G5   global, previous 5 years
     GA   global, all previous years (expanding)
     N5   normalised score |r|/sigma_i, previous 5 years        sigma_i = max(sd of last <=5 log yields, 0.05)
     NC5  normalised + Mondrian by crop (fallback to N5 when < 40 scores)
     NH5  normalised + Mondrian by history class (>=3 earlier records / fewer)
     NHC5 normalised + Mondrian by crop x history class (fallback NH5 when < 40)
     ACI  N5 with adaptive conformal inference (Gibbs & Candes 2021): alpha_Y updated from last year's miscoverage
   Target 80%. Metrics: coverage overall / by year / crop / history class / rain-missing / unseen state-season,
   median relative width, mean interval score (Winkler, alpha=0.2).
3. Selection rule (written before results were computed): among variants with overall coverage >= 0.78 and every
   crop >= 0.70, choose the lowest mean interval score; ties (< 1%) -> the simpler variant.
Outputs: reports/tables/v22/interval_*.csv, reports/tables/v22/m6h_oof.csv.gz
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pramana import config as C  # noqa: E402
from pramana.data.panel import mask_unverified  # noqa: E402
from pramana.evaluation.temporal import relabel, three_way_fold  # noqa: E402
from pramana.models.forecasters import ResidualModel, refill_history  # noqa: E402

OUT = C.REPORTS / "tables" / "v22"
COV = 0.80
M6H = dict(baseline="mean3", learner="ridge", params={"alpha": 1000.0}, shrink=1.0, groups=("hist",))
SIG_FLOOR = 0.05
MIN_GROUP = 40


def sigma(df: pd.DataFrame, sd_med: pd.Series) -> np.ndarray:
    s = df["sd_log"].fillna(df["crop"].map(sd_med)).fillna(0.15).to_numpy(float)
    return np.maximum(s, SIG_FLOOR)


def oof_predictions() -> pd.DataFrame:
    panel = mask_unverified(pd.read_csv(C.ROOT / "data" / "processed" / "panel_v22_dev_1997_2017.csv.gz"))
    rows = []
    for Y in range(2004, 2018):
        dd = relabel(panel, three_way_fold(Y))
        dd = refill_history(dd, dd["split"] == "train")
        tr, te = dd[dd.split == "train"], dd[dd.split == "test"].copy()
        m = ResidualModel(**M6H).fit(tr, fit_intervals=False)
        sd_med = tr.groupby("crop")["sd_log"].median()
        te["pred"] = m.predict(te)
        te["sigma"] = sigma(te, sd_med)
        rows.append(te[["state", "crop", "season", "year", "yield_t_ha", "pred", "sigma", "n_prev", "mean3_log_missing",
                        "rain_missing", "sd_log"]])
    o = pd.concat(rows, ignore_index=True)
    o["r"] = np.log(o["yield_t_ha"] / o["pred"])
    o["hist_class"] = np.where(o["n_prev"] >= 3, "3+ earlier records", "<3 earlier records")
    # unseen = this crop-state-season had no earlier official record at all
    o["unseen"] = o["mean3_log_missing"] == 1
    return o


def cq(scores: np.ndarray, cov: float) -> float:
    n = len(scores)
    if n == 0:
        return np.nan
    return float(np.quantile(scores, min(1.0, math.ceil((n + 1) * cov) / n), method="higher"))


def intervals(o: pd.DataFrame, variant: str) -> pd.DataFrame:
    res = []
    alpha_t = 1 - COV
    for Y in range(2008, 2018):
        te = o[o.year == Y].copy()
        win = {"G2": 2, "GA": 99}.get(variant, 5)
        pool = o[(o.year < Y) & (o.year >= Y - win)]
        norm = variant not in ("G2", "G5", "GA")
        ps = (pool["r"].abs() / pool["sigma"]) if norm else pool["r"].abs()
        cov = 1 - alpha_t if variant == "ACI" else COV
        cov = float(np.clip(cov, 0.5, 0.99))
        q_glob = cq(ps.to_numpy(), cov)
        q = np.full(len(te), q_glob)
        if variant in ("NC5", "NH5", "NHC5"):
            gcols = {"NC5": ["crop"], "NH5": ["hist_class"], "NHC5": ["crop", "hist_class"]}[variant]
            gp = pool.assign(s=ps.to_numpy())
            fb = {}
            if variant == "NHC5":   # fallback = history-class quantile
                fb = {h: cq(g["s"].to_numpy(), cov) for h, g in gp.groupby("hist_class")}
            for key, g in gp.groupby(gcols):
                key = key if isinstance(key, tuple) else (key,)
                m = np.ones(len(te), bool)
                for c, k in zip(gcols, key):
                    m &= (te[c] == k).to_numpy()
                if len(g) >= MIN_GROUP:
                    q[m] = cq(g["s"].to_numpy(), cov)
                elif variant == "NHC5":
                    q[m] = fb.get(key[1], q_glob)
            if variant == "NHC5":   # groups never seen in the pool -> history-class quantile
                seen = set(map(tuple, gp[gcols].drop_duplicates().to_numpy()))
                for i, (c, h) in enumerate(zip(te["crop"], te["hist_class"])):
                    if (c, h) not in seen:
                        q[i] = fb.get(h, q_glob)
        half = q * (te["sigma"].to_numpy() if norm else 1.0)
        te["lo"], te["hi"] = te["pred"] * np.exp(-half), te["pred"] * np.exp(half)
        te["covered"] = (te["yield_t_ha"] >= te["lo"]) & (te["yield_t_ha"] <= te["hi"])
        te["rel_width"] = (te["hi"] - te["lo"]) / te["pred"]
        a = 0.2
        y = te["yield_t_ha"]
        te["interval_score"] = ((te["hi"] - te["lo"]) + (2 / a) * (te["lo"] - y).clip(lower=0)
                                + (2 / a) * (y - te["hi"]).clip(lower=0)) / te["pred"]
        te["variant"], te["nominal_used"] = variant, cov
        res.append(te)
        if variant == "ACI":
            err = 1 - te["covered"].mean()
            alpha_t = alpha_t + 0.5 * ((1 - COV) - err)     # gamma = 0.5 per year (yearly batches)
    return pd.concat(res, ignore_index=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    o = oof_predictions()
    o.to_csv(OUT / "m6h_oof.csv.gz", index=False)
    # residual drift over time
    drift = o.groupby("year")["r"].agg(n="size", mean_r="mean", q80_abs=lambda r: np.quantile(np.abs(r), 0.8),
                                        sd="std").reset_index()
    drift.to_csv(OUT / "interval_residual_drift.csv", index=False)
    variants = ["G2", "G5", "GA", "N5", "NC5", "NH5", "NHC5", "ACI"]
    allr = pd.concat([intervals(o, v) for v in variants], ignore_index=True)
    allr.to_csv(OUT / "interval_cases.csv.gz", index=False)

    def agg(g):
        return pd.Series({"n": len(g), "coverage": g["covered"].mean(), "median_rel_width": g["rel_width"].median(),
                          "mean_interval_score": g["interval_score"].mean()})
    S = allr.groupby("variant").apply(agg, include_groups=False)
    by = {}
    for col in ["crop", "hist_class", "rain_missing", "unseen", "year"]:
        t = allr.groupby(["variant", col])["covered"].mean().unstack()
        t.to_csv(OUT / f"interval_coverage_by_{col}.csv")
        by[col] = t
    S["worst_crop_coverage"] = by["crop"].min(axis=1)
    S["worst_year_coverage"] = by["year"].min(axis=1)
    S["coverage_<3_records"] = by["hist_class"]["<3 earlier records"]
    S["coverage_unseen"] = by["unseen"].get(True, np.nan)
    ok = S[(S.coverage >= 0.78) & (S.worst_crop_coverage >= 0.70)]
    simplicity = {v: i for i, v in enumerate(["G5", "G2", "GA", "N5", "NH5", "NC5", "NHC5", "ACI"])}
    if len(ok):
        best_score = ok["mean_interval_score"].min()
        tied = ok[ok["mean_interval_score"] <= best_score * 1.01]
        chosen = min(tied.index, key=lambda v: simplicity[v])
    else:
        chosen = None
    S["selected"] = [v == chosen for v in S.index]
    S.to_csv(OUT / "interval_summary.csv")
    print(drift.round(3).to_string())
    print(S.round(3).to_string())
    print("selected:", chosen)


if __name__ == "__main__":
    main()

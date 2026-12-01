"""v2.2 Task 2 - controlled predictor comparison on development years only.

Design (nested temporal validation): for every target year Y = 2004..2017
    train <= Y-3 | inner validation Y-2..Y-1 (hyper-parameter / ensemble-weight choice) | predict Y
2018-2022 are NOT loaded here (sealed final test, scripts/23_v22_final_test.py).

Data configurations
    verified   NASA POWER + SoilGrids set to missing (v2.2 primary configuration, pramana.data.panel.mask_unverified)
    full       all v2.1 inputs (only to measure the NASA / soil feature groups)

Models: M1 persistence, M2 3-year mean, M2t robust trend, M6 v2.1 (fixed alpha=100, shrink=0.5), M6 variants with
feature groups (alpha in {10,100,1000}, shrink in {0.5,1} chosen per fold on the inner validation years), and a
validation-selected convex ensemble of {M1, M2, M2t, best M6 variant} (weights on a 0.1 grid, chosen per fold).

Outputs: reports/tables/v22/predictor_oof.csv.gz, predictor_summary.csv, predictor_by_period.csv,
predictor_by_crop.csv, predictor_bootstrap.csv, predictor_group_benefit.csv
"""
from __future__ import annotations

import itertools
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pramana import config as C  # noqa: E402
from pramana.data.panel import mask_unverified  # noqa: E402
from pramana.evaluation.temporal import relabel, three_way_fold  # noqa: E402
from pramana.models.forecasters import ResidualModel, refill_history  # noqa: E402

OUT = C.REPORTS / "tables" / "v22"
DEV_YEARS = tuple(range(2004, 2018))
GRID = [(a, s) for a in (10.0, 100.0, 1000.0) for s in (0.5, 1.0)]
VARIANTS = {  # name: (data configuration, feature groups)
    "M6 hist": ("verified", ("hist",)),
    "M6 rain+hist": ("verified", ("rain", "hist", "missing")),
    "M6 rain+agro+hist": ("verified", ("rain", "agro", "hist", "missing")),
    "M6 rain+agro+crop+hist": ("verified", ("rain", "agro", "crop_rain", "hist", "missing")),
    "M6 rain+agro+hist+trend": ("verified", ("rain", "agro", "hist", "missing", "trend")),
    "M6 rain+hist+nasa (unverified)": ("full", ("rain", "nasa", "hist", "missing")),
    "M6 rain+hist+soil (unverified)": ("full", ("rain", "soil", "hist", "missing")),
}


def male(y, p):
    return float(np.mean(np.abs(np.log(p) - np.log(y))))


def fit_res(train, groups, alpha, shrink):
    return ResidualModel("mean3", "ridge", {"alpha": alpha}, shrink, groups=groups).fit(train, fit_intervals=False)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    panel = pd.read_csv(C.ROOT / "data" / "processed" / "panel_v22_dev_1997_2017.csv.gz")
    assert panel["year"].max() <= 2017
    data = {"full": panel, "verified": mask_unverified(panel)}
    rows = []
    for Y in DEV_YEARS:
        t0 = time.time()
        fold = three_way_fold(Y)
        F = {}
        for k, dd in data.items():
            dd = relabel(dd, fold)
            F[k] = refill_history(dd, dd["split"] == "train")
        base = F["verified"]
        tr, va, te = (base[base.split == s] for s in ("train", "validation", "test"))
        preds_te = {"M1 persistence": np.exp(te["lag1_log"]), "M2 3-year mean": np.exp(te["mean3_log"]),
                    "M2t robust trend": np.exp(te["trend_log"])}
        preds_va = {"M1 persistence": np.exp(va["lag1_log"]), "M2 3-year mean": np.exp(va["mean3_log"]),
                    "M2t robust trend": np.exp(va["trend_log"])}
        f = F["full"]
        m = ResidualModel("mean3", "ridge", {"alpha": 100.0}, 0.5).fit(f[f.split == "train"], fit_intervals=False)
        preds_te["M6 v2.1 (full inputs)"] = m.predict(f[f.split == "test"])
        m = ResidualModel("mean3", "ridge", {"alpha": 100.0}, 0.5).fit(tr, fit_intervals=False)
        preds_te["M6 v2.1 config, verified inputs"] = m.predict(te)
        chosen = {}
        for name, (cfg, groups) in VARIANTS.items():
            g = F[cfg]
            gtr, gva, gte = (g[g.split == s] for s in ("train", "validation", "test"))
            best = min(GRID, key=lambda h: male(gva["yield_t_ha"], fit_res(gtr, groups, *h).predict(gva)))
            mm = fit_res(gtr, groups, *best)
            preds_te[name], chosen[name] = mm.predict(gte), best
            if cfg == "verified":
                preds_va[name] = mm.predict(gva)
        # validation-selected ensemble over {M1, M2, M2t, best verified M6 variant on the inner years}
        ver = [n for n, (c, _) in VARIANTS.items() if c == "verified"]
        best_m6 = min(ver, key=lambda n: male(va["yield_t_ha"], preds_va[n]))
        comps = ["M1 persistence", "M2 3-year mean", "M2t robust trend", best_m6]
        lv = np.log(np.column_stack([np.asarray(preds_va[c], float) for c in comps]))
        lt = np.log(np.column_stack([np.asarray(preds_te[c], float) for c in comps]))
        w_grid = [w for w in itertools.product(range(11), repeat=4) if sum(w) == 10]
        w = min(w_grid, key=lambda w: np.mean(np.abs(lv @ (np.array(w) / 10) - np.log(va["yield_t_ha"].to_numpy()))))
        preds_te["Ensemble (validation-selected)"] = np.exp(lt @ (np.array(w) / 10))
        meta = te[["state", "crop", "season", "year", "yield_t_ha", "n_prev", "rain_missing"]].reset_index(drop=True)
        for k, p in preds_te.items():
            r = meta.copy()
            r["model"], r["pred"] = k, np.asarray(p, float)
            r["hyper"] = str(chosen.get(k, "")) if k in chosen else (f"weights {dict(zip(comps, np.array(w) / 10))}" if k.startswith("Ensemble") else "")
            rows.append(r)
        print(f"Y={Y} n={len(te)} best inner M6={best_m6} ens={w} {time.time() - t0:.1f}s", flush=True)
    oof = pd.concat(rows, ignore_index=True)
    oof["ale"] = np.abs(np.log(oof["pred"] / oof["yield_t_ha"]))
    oof["ape"] = np.abs(oof["pred"] / oof["yield_t_ha"] - 1)
    oof.to_csv(OUT / "predictor_oof.csv.gz", index=False)
    summarise(oof)


def summarise(oof: pd.DataFrame):
    def agg(g):
        y, p = g["yield_t_ha"].to_numpy(), g["pred"].to_numpy()
        return pd.Series({"n": len(g), "MALE": g["ale"].mean(), "MAPE_pct": 100 * g["ape"].mean(),
                          "MdAPE_pct": 100 * g["ape"].median(), "MAE_t_ha": np.mean(np.abs(p - y)),
                          "RMSE_t_ha": np.sqrt(np.mean((p - y) ** 2)),
                          "R2_pct": 100 * (1 - np.sum((p - y) ** 2) / np.sum((y - y.mean()) ** 2)),
                          "share_APE_gt_30_pct": 100 * (g["ape"] > 0.3).mean()})
    S = oof.groupby("model").apply(agg, include_groups=False).sort_values("MALE")
    S.to_csv(OUT / "predictor_summary.csv")
    oof["period"] = np.where(oof["year"] <= 2011, "2004-2011", "2012-2017")
    oof.groupby(["period", "model"]).apply(agg, include_groups=False).to_csv(OUT / "predictor_by_period.csv")
    oof.groupby(["crop", "model"]).apply(agg, include_groups=False).to_csv(OUT / "predictor_by_crop.csv")
    oof.groupby(["year", "model"])["ale"].mean().unstack().to_csv(OUT / "predictor_by_year.csv")
    # paired cluster bootstrap (clusters = state-year) of MALE differences
    rng = np.random.default_rng(2202)
    piv = oof.pivot_table(index=["state", "crop", "season", "year"], columns="model", values="ale")
    cl = piv.index.get_level_values("state") + "_" + piv.index.get_level_values("year").astype(str)
    codes, uniq = pd.factorize(cl)
    sums = pd.DataFrame(piv.to_numpy(), columns=piv.columns).groupby(codes).sum()
    cnt = pd.Series(1, index=range(len(codes))).groupby(codes).sum()
    B = 2000
    idx = rng.integers(0, len(uniq), size=(B, len(uniq)))
    boot_n = cnt.to_numpy()[idx].sum(1)
    out = []
    for ref in ["M1 persistence", "M6 v2.1 (full inputs)"]:
        for mname in piv.columns:
            if mname == ref:
                continue
            dsum = (sums[mname] - sums[ref]).to_numpy()
            bs = dsum[idx].sum(1) / boot_n
            out.append({"model": mname, "reference": ref, "MALE_diff": float((piv[mname] - piv[ref]).mean()),
                        "ci_lo": float(np.quantile(bs, 0.025)), "ci_hi": float(np.quantile(bs, 0.975)),
                        "significant_better": bool(np.quantile(bs, 0.975) < 0)})
    pd.DataFrame(out).to_csv(OUT / "predictor_bootstrap.csv", index=False)
    # feature-group benefit: each step against the step before it
    steps = [("M6 hist", "M6 rain+hist", "IMD rainfall (+ missing flag)"),
             ("M6 rain+hist", "M6 rain+agro+hist", "agronomic rain response"),
             ("M6 rain+agro+hist", "M6 rain+agro+crop+hist", "crop-specific rain sensitivity"),
             ("M6 rain+agro+hist", "M6 rain+agro+hist+trend", "trend gap"),
             ("M6 rain+hist", "M6 rain+hist+nasa (unverified)", "NASA POWER anomalies"),
             ("M6 rain+hist", "M6 rain+hist+soil (unverified)", "SoilGrids soil"),
             ("M2 3-year mean", "M6 hist", "history dynamics over 3-year mean")]
    gb = []
    for a, b, what in steps:
        dsum = (sums[b] - sums[a]).to_numpy()
        bs = dsum[idx].sum(1) / boot_n
        gb.append({"feature_group": what, "from": a, "to": b, "MALE_change": float((piv[b] - piv[a]).mean()),
                   "ci_lo": float(np.quantile(bs, 0.025)), "ci_hi": float(np.quantile(bs, 0.975))})
    pd.DataFrame(gb).to_csv(OUT / "predictor_group_benefit.csv", index=False)
    print(S.round(4).to_string())
    print(pd.DataFrame(gb).round(4).to_string())


if __name__ == "__main__":
    main()

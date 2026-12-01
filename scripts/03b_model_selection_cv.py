"""Phase 3a - rolling-origin model selection (expanding window, target years 2004-2011 only).

For every target year Y in 2004..2011: train on years <= Y-1, predict Y. History fallbacks are
recomputed from each fold's training rows. The 2012-2014 benchmark years are never touched here.

Outputs: reports/tables/p3_cv_oof_predictions.csv.gz, p3_cv_config_scores.csv, p3_cv_selected.json
"""
from __future__ import annotations

import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pramana import config as C  # noqa: E402
from pramana.evaluation.temporal import TUNING_YEARS  # noqa: E402
from pramana.models.forecasters import NaiveForecaster, ResidualModel, add_history_stats, metrics, refill_history  # noqa: E402
from pramana.models.yield_model import YieldModel  # noqa: E402

T = C.REPORTS / "tables"

LEARNERS = {
    "ridge_a1": ("ridge", {"alpha": 1.0}), "ridge_a10": ("ridge", {"alpha": 10.0}), "ridge_a100": ("ridge", {"alpha": 100.0}),
    "hgb_small": ("hgb", {"max_iter": 150, "max_leaf_nodes": 6, "min_samples_leaf": 40, "learning_rate": 0.03}),
    "hgb_medium": ("hgb", {"max_iter": 300, "max_leaf_nodes": 12, "min_samples_leaf": 20, "learning_rate": 0.03}),
    "gbr_d2": ("gbr", {"n_estimators": 200, "max_depth": 2, "min_samples_leaf": 30, "learning_rate": 0.03}),
    "rf_leaf30": ("rf", {"n_estimators": 300, "min_samples_leaf": 30}),
}
BASES = ["persistence", "mean3", "trend"]
SHRINKS = [0.0, 0.25, 0.5, 0.75, 1.0]
BLEND_W = [0.0, 0.25, 0.5, 0.75, 1.0]


def main():
    d = add_history_stats(pd.read_csv(C.INTEGRATED))
    rows, times = [], {}
    for Y in TUNING_YEARS:
        train_mask = d["year"] <= Y - 1
        dd = refill_history(d[d["year"] <= Y], train_mask[d["year"] <= Y])
        tr, te = dd[dd["year"] <= Y - 1], dd[dd["year"] == Y]
        out = te[["crop", "state", "season", "year", "yield_t_ha"]].copy()
        for k in ("crop_mean", "persistence", "mean3", "trend"):
            out[f"naive_{k}"] = NaiveForecaster(k).fit(tr).predict(te)
        for fs, name in (("baseline", "M3_base_paper_inputs"), ("weather_soil", "M4_weather_soil"), ("enhanced", "M5_enhanced")):
            t0 = time.perf_counter()
            out[name] = YieldModel(fs).fit(tr).predict(te)
            times.setdefault(name, []).append(time.perf_counter() - t0)
        for base, (lname, (kind, params)) in itertools.product(BASES, LEARNERS.items()):
            t0 = time.perf_counter()
            m = ResidualModel(base, kind, params, shrink=1.0)
            m.fit(tr, interval_alphas=()) if False else None
            m.clim_ = tr.groupby(["state", "window"])[["t2m", "tmax", "tmin_winter", "rh", "srad", "gwr"]].mean()
            m.sd_med_ = tr.groupby("crop")["sd_log"].median()
            X = m._derive(tr)
            r = np.log(tr["yield_t_ha"].to_numpy()) - m.base_log(tr)
            m.point_ = m._pipe().fit(X, r)
            f = m.point_.predict(m._derive(te))
            out[f"res_{base}_{lname}"] = f            # raw residual prediction; shrink applied below
            times.setdefault(f"res_{lname}", []).append(time.perf_counter() - t0)
        rows.append(out)
        print("fold", Y, len(te), flush=True)
    oof = pd.concat(rows)
    oof.to_csv(T / "p3_cv_oof_predictions.csv.gz", index=False)

    # score every configuration on all OOF records 2004-2011
    y = oof["yield_t_ha"].to_numpy()
    base_col = {"persistence": "naive_persistence", "mean3": "naive_mean3", "trend": "naive_trend"}
    scores = []
    for c in ["naive_crop_mean", "naive_persistence", "naive_mean3", "naive_trend",
              "M3_base_paper_inputs", "M4_weather_soil", "M5_enhanced"]:
        scores.append({"config": c, "family": "reference", **metrics(y, oof[c].to_numpy())})
    for base, lname in itertools.product(BASES, LEARNERS):
        f = oof[f"res_{base}_{lname}"].to_numpy()
        for s in SHRINKS:
            p = oof[base_col[base]].to_numpy() * np.exp(s * f)
            scores.append({"config": f"M6 residual | base={base} | {lname} | shrink={s}", "family": "M6",
                           "base": base, "learner": lname, "shrink": s, **metrics(y, p)})
    for base, w in itertools.product(BASES, BLEND_W):
        p = np.exp(w * np.log(oof["M5_enhanced"]) + (1 - w) * np.log(oof[base_col[base]]))
        scores.append({"config": f"blend | base={base} | w_M5={w}", "family": "blend", "base": base, "w_M5": w, **metrics(y, p)})
    sc = pd.DataFrame(scores).sort_values("MALE")
    sc.to_csv(T / "p3_cv_config_scores.csv", index=False)

    # per-year stability of the best configurations
    best_m6 = sc[sc.family == "M6"].iloc[0]
    sel = {"selection_metric": "MALE = mean |log(pred) - log(actual)| over all OOF records 2004-2011",
           "best_M6": best_m6[["config", "base", "learner", "shrink", "MALE", "MAPE_pct", "R2_pct"]].to_dict(),
           "best_blend": sc[sc.family == "blend"].iloc[0][["config", "MALE", "MAPE_pct"]].to_dict(),
           "reference": sc[sc.family == "reference"][["config", "MALE", "MAPE_pct", "R2_pct"]].to_dict("records"),
           "fit_seconds_mean": {k: float(np.mean(v)) for k, v in times.items()},
           "oof_records": int(len(oof)), "years": list(TUNING_YEARS)}
    (T / "p3_cv_selected.json").write_text(json.dumps(sel, indent=1, default=float))
    pd.set_option("display.width", 220)
    print(sc[["config", "MALE", "MAPE_pct", "MdAPE_pct", "R2_pct", "MAE_t_ha"]].head(25).round(4).to_string(index=False))
    print(sc[sc.family == "reference"][["config", "MALE", "MAPE_pct", "MdAPE_pct", "R2_pct", "MAE_t_ha"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()

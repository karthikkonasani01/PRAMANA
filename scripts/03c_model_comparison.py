"""Phase 3b - model comparison M0-M6 on identical records and splits.

1. Select the M6 configuration from the rolling-origin CV scores (years 2004-2011 only) with a rule
   fixed in advance: lowest MALE; any configuration within 0.5% of it counts as tied, and among ties
   the simplest learner family wins (ridge < gbr < hgb < rf), then the lowest MALE.
2. Fixed benchmark (train 1997-2009, calibration 2010-11, test 2012-14 - previously seen): metrics for
   train / validation / test, per crop, per state, clustered bootstrap CIs (resampling crop-state-season
   series) and paired differences against M2 and M1.
3. Rolling-origin expanding-window evaluation for target years 2005-2014 (train <= Y-1).
4. Feature importance (M5 permutation on 2010-11; M6 standardised ridge coefficients + permutation),
   runtime, refit reproducibility, figures.

Outputs: reports/tables/p3_*.csv|json, reports/figures/p3_*.png, models/pramana_m6_residual.joblib
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pramana.serialization import load_model, save_model  # noqa: E402,F401
from pramana import config as C  # noqa: E402
from pramana.models.forecasters import NaiveForecaster, ResidualModel, add_history_stats, metrics, refill_history  # noqa: E402
from pramana.models.yield_model import YieldModel  # noqa: E402

T, F = C.REPORTS / "tables", C.REPORTS / "figures"
LEARNER_ORDER = ["ridge", "gbr", "hgb", "rf"]
SPECS = json.loads(json.dumps({  # same grid as 03b
    "ridge_a1": ["ridge", {"alpha": 1.0}], "ridge_a10": ["ridge", {"alpha": 10.0}], "ridge_a100": ["ridge", {"alpha": 100.0}],
    "hgb_small": ["hgb", {"max_iter": 150, "max_leaf_nodes": 6, "min_samples_leaf": 40, "learning_rate": 0.03}],
    "hgb_medium": ["hgb", {"max_iter": 300, "max_leaf_nodes": 12, "min_samples_leaf": 20, "learning_rate": 0.03}],
    "gbr_d2": ["gbr", {"n_estimators": 200, "max_depth": 2, "min_samples_leaf": 30, "learning_rate": 0.03}],
    "rf_leaf30": ["rf", {"n_estimators": 300, "min_samples_leaf": 30}]}))
MODEL_ORDER = ["M0 crop mean", "M1 persistence", "M2 3-year mean", "M3 base-paper inputs", "M4 weather+soil (no history)",
               "M5 enhanced (v1)", "M6 residual (v2)"]


def select_m6() -> dict:
    sc = pd.read_csv(T / "p3_cv_config_scores.csv")
    m6 = sc[sc.family == "M6"].copy()
    best = m6["MALE"].min()
    tied = m6[m6["MALE"] <= best * 1.005].copy()
    tied["family_rank"] = tied["learner"].map(lambda l: LEARNER_ORDER.index(SPECS[l][0]))
    pick = tied.sort_values(["family_rank", "MALE"]).iloc[0]
    kind, params = SPECS[pick["learner"]]
    return {"base": pick["base"], "learner_name": pick["learner"], "learner": kind, "params": params,
            "shrink": float(pick["shrink"]), "cv_MALE": float(pick["MALE"]), "cv_best_MALE_any": float(best),
            "n_tied_configs": int(len(tied)), "rule": "lowest MALE; within 0.5% = tie; simplest family (ridge<gbr<hgb<rf)"}


def fit_all(tr: pd.DataFrame, cfg: dict) -> dict:
    models, secs = {}, {}
    for name, mk in [("M0 crop mean", lambda: NaiveForecaster("crop_mean")),
                     ("M1 persistence", lambda: NaiveForecaster("persistence")),
                     ("M2 3-year mean", lambda: NaiveForecaster("mean3")),
                     ("M3 base-paper inputs", lambda: YieldModel("baseline")),
                     ("M4 weather+soil (no history)", lambda: YieldModel("weather_soil")),
                     ("M5 enhanced (v1)", lambda: YieldModel("enhanced")),
                     ("M6 residual (v2)", lambda: ResidualModel(cfg["base"], cfg["learner"], cfg["params"], cfg["shrink"]))]:
        t0 = time.perf_counter()
        models[name] = mk().fit(tr)
        secs[name] = time.perf_counter() - t0
    return models, secs


def cluster_bootstrap(test: pd.DataFrame, preds: dict, n_boot: int = 2000, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    groups = test.groupby(["crop", "state", "season"]).indices
    keys = list(groups)
    y = test["yield_t_ha"].to_numpy()
    stats = {m: {"MAE": [], "MAPE": [], "MALE": []} for m in preds}
    diffs = {m: {"vs_M2_MALE": [], "vs_M1_MALE": [], "vs_M2_MAPE": []} for m in preds}
    for _ in range(n_boot):
        idx = np.concatenate([groups[keys[i]] for i in rng.integers(0, len(keys), len(keys))])
        yy = y[idx]
        male = {m: np.mean(np.abs(np.log(p[idx]) - np.log(yy))) for m, p in preds.items()}
        mape = {m: 100 * np.mean(np.abs(p[idx] - yy) / yy) for m, p in preds.items()}
        for m, p in preds.items():
            stats[m]["MAE"].append(np.mean(np.abs(p[idx] - yy)))
            stats[m]["MAPE"].append(mape[m])
            stats[m]["MALE"].append(male[m])
            diffs[m]["vs_M2_MALE"].append(male[m] - male["M2 3-year mean"])
            diffs[m]["vs_M1_MALE"].append(male[m] - male["M1 persistence"])
            diffs[m]["vs_M2_MAPE"].append(mape[m] - mape["M2 3-year mean"])
    rows = []
    for m in preds:
        r = {"model": m}
        for k, v in {**stats[m], **diffs[m]}.items():
            lo, hi = np.percentile(v, [2.5, 97.5])
            r[f"{k}_ci_lo"], r[f"{k}_ci_hi"] = lo, hi
        r["P(MALE lower than M2)"] = float(np.mean(np.array(diffs[m]["vs_M2_MALE"]) < 0))
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    t_start = time.perf_counter()
    cfg = select_m6()
    d0 = add_history_stats(pd.read_csv(C.INTEGRATED))

    # ---------------------------------------------------------------- fixed benchmark
    d = refill_history(d0, d0["split"] == "train")
    tr, va, te = (d[d.split == s] for s in ("train", "validation", "test"))
    models, secs = fit_all(tr, cfg)
    rows, preds_te = [], {}
    for name, m in models.items():
        for part, df in (("train", tr), ("validation", va), ("test", te)):
            p = m.predict(df)
            rows.append({"model": name, "part": part, **metrics(df["yield_t_ha"].to_numpy(), p), "fit_seconds": secs[name]})
            if part == "test":
                preds_te[name] = p
    bench = pd.DataFrame(rows)
    bench.to_csv(T / "p3_benchmark_metrics.csv", index=False)

    # within-crop R2, per crop, per state
    pc, ps = [], []
    for name, p in preds_te.items():
        tt = te.assign(p=p)
        for crop, g in tt.groupby("crop"):
            pc.append({"model": name, "crop": crop, **metrics(g["yield_t_ha"].to_numpy(), g["p"].to_numpy())})
        for st, g in tt.groupby("state"):
            if len(g) >= 10:
                ps.append({"model": name, "state": st, **metrics(g["yield_t_ha"].to_numpy(), g["p"].to_numpy())})
    pd.DataFrame(pc).to_csv(T / "p3_benchmark_by_crop.csv", index=False)
    pd.DataFrame(ps).to_csv(T / "p3_benchmark_by_state.csv", index=False)

    boot = cluster_bootstrap(te, preds_te)
    boot.to_csv(T / "p3_benchmark_bootstrap_ci.csv", index=False)

    # ---------------------------------------------------------------- rolling origin (expanding window)
    roll = []
    for Y in range(2005, 2015):
        mask = d0["year"] <= Y
        dd = refill_history(d0[mask], (d0["year"] <= Y - 1)[mask])
        trY, teY = dd[dd.year <= Y - 1], dd[dd.year == Y]
        mY, _ = fit_all(trY, cfg)
        for name, m in mY.items():
            roll.append({"model": name, "year": Y, "role": "tuning year" if Y <= 2011 else "benchmark year",
                         **metrics(teY["yield_t_ha"].to_numpy(), m.predict(teY))})
    roll = pd.DataFrame(roll)
    roll.to_csv(T / "p3_rolling_origin_by_year.csv", index=False)

    # ---------------------------------------------------------------- importance
    m5, m6 = models["M5 enhanced (v1)"], models["M6 residual (v2)"]
    y_va = np.log(va["yield_t_ha"].to_numpy())
    pi5 = permutation_importance(m5.point_, va[m5.columns_], y_va, n_repeats=10, random_state=0, scoring="neg_mean_absolute_error")
    imp5 = pd.DataFrame({"model": "M5 enhanced (v1)", "feature": m5.columns_, "importance": pi5.importances_mean})
    X6 = m6._derive(va)
    r_va = y_va - m6.base_log(va)
    pi6 = permutation_importance(m6.point_, X6, r_va, n_repeats=10, random_state=0, scoring="neg_mean_absolute_error")
    imp6 = pd.DataFrame({"model": "M6 residual (v2)", "feature": list(X6.columns), "importance": pi6.importances_mean})
    pd.concat([imp5, imp6]).sort_values(["model", "importance"], ascending=[True, False]).to_csv(T / "p3_feature_importance_validation.csv", index=False)
    if cfg["learner"] == "ridge":
        names = m6.point_.named_steps["prep"].get_feature_names_out()
        coef = pd.DataFrame({"feature": names, "standardised_coefficient": m6.point_.named_steps["m"].coef_})
        coef["abs"] = coef["standardised_coefficient"].abs()
        coef.sort_values("abs", ascending=False).drop(columns="abs").to_csv(T / "p3_m6_ridge_coefficients.csv", index=False)

    # ---------------------------------------------------------------- reproducibility
    again = ResidualModel(cfg["base"], cfg["learner"], cfg["params"], cfg["shrink"]).fit(tr)
    repro = bool(np.array_equal(again.predict(te), m6.predict(te)))
    save_model(m6, C.MODELS_DIR / "pramana_m6_residual.joblib")

    # ---------------------------------------------------------------- figures
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, name in zip(axes, ["M2 3-year mean", "M5 enhanced (v1)", "M6 residual (v2)"]):
        ax.scatter(te["yield_t_ha"], preds_te[name], s=8, alpha=0.5)
        lim = [0.1, te["yield_t_ha"].max() * 1.1]
        ax.plot(lim, lim, color="k", lw=1)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_title(name, fontsize=10); ax.set_xlabel("reported yield, t/ha"); ax.set_ylabel("predicted, t/ha")
    fig.tight_layout(); fig.savefig(F / "p3_pred_vs_actual_test.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.2))
    for name in ["M1 persistence", "M2 3-year mean", "M5 enhanced (v1)", "M6 residual (v2)"]:
        g = roll[roll.model == name]
        ax.plot(g["year"], g["MALE"], marker="o", label=name)
    ax.axvspan(2011.5, 2014.5, color="grey", alpha=0.15, label="previously-seen benchmark years")
    ax.set_ylabel("mean |log error|"); ax.set_xlabel("target year (train <= Y-1)"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(F / "p3_rolling_origin_male.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.2))
    res = pd.DataFrame({"crop": te["crop"], **{n: np.log(preds_te[n] / te["yield_t_ha"]) for n in ["M2 3-year mean", "M6 residual (v2)"]}})
    pos = np.arange(res["crop"].nunique())
    for k, n in enumerate(["M2 3-year mean", "M6 residual (v2)"]):
        data = [g[n].to_numpy() for _, g in res.groupby("crop")]
        ax.boxplot(data, positions=pos + (k - 0.5) * 0.35, widths=0.3, showfliers=False)
    ax.set_xticks(pos); ax.set_xticklabels(sorted(res["crop"].unique()), rotation=20, fontsize=8)
    ax.axhline(0, color="k", lw=0.8); ax.set_ylabel("log(pred / actual), test 2012-14 (left M2, right M6)")
    fig.tight_layout(); fig.savefig(F / "p3_residuals_by_crop.png", dpi=130); plt.close(fig)

    summary = {"selected_M6": cfg, "refit_reproducible": repro, "runtime_seconds": time.perf_counter() - t_start,
               "fit_seconds": secs}
    (T / "p3_model_selection.json").write_text(json.dumps(summary, indent=1, default=float))
    pd.set_option("display.width", 220)
    print(json.dumps(cfg, indent=1))
    print(bench[bench.part == "test"][["model", "R2_pct", "MAE_t_ha", "RMSE_t_ha", "MAPE_pct", "MdAPE_pct", "MALE"]].round(3).to_string(index=False))
    print(bench[bench.part == "validation"][["model", "R2_pct", "MAPE_pct", "MALE"]].round(3).to_string(index=False))
    print(boot[["model", "MALE_ci_lo", "MALE_ci_hi", "vs_M2_MALE_ci_lo", "vs_M2_MALE_ci_hi", "P(MALE lower than M2)"]].round(4).to_string(index=False))
    print(roll.pivot(index="year", columns="model", values="MALE").round(3).to_string())


if __name__ == "__main__":
    main()

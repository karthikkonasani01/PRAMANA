"""Phase 3c - paired clustered bootstrap on the rolling-origin OOF predictions (tuning years 2004-2011):
is the selected M6 better than M1 / M2 / M5 on the years used to select it?  -> p3_cv_bootstrap.csv"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pramana import config as C  # noqa: E402

T = C.REPORTS / "tables"


def main():
    oof = pd.read_csv(T / "p3_cv_oof_predictions.csv.gz")
    sel = json.loads((T / "p3_model_selection.json").read_text())["selected_M6"]
    base = {"mean3": "naive_mean3", "persistence": "naive_persistence", "trend": "naive_trend"}[sel["base"]]
    preds = {"M1 persistence": oof["naive_persistence"], "M2 3-year mean": oof["naive_mean3"], "M5 enhanced (v1)": oof["M5_enhanced"],
             "M6 residual (v2)": oof[base] * np.exp(sel["shrink"] * oof[f"res_{sel['base']}_{sel['learner_name']}"])}
    y = oof["yield_t_ha"].to_numpy()
    err = {k: np.abs(np.log(v.to_numpy()) - np.log(y)) for k, v in preds.items()}
    groups = list(oof.groupby(["crop", "state", "season"]).indices.values())
    rng = np.random.default_rng(11)
    rows = []
    for other in ["M1 persistence", "M2 3-year mean", "M5 enhanced (v1)"]:
        diffs = []
        for _ in range(2000):
            idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
            diffs.append(err["M6 residual (v2)"][idx].mean() - err[other][idx].mean())
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        rows.append({"comparison": f"M6 - {other}", "MALE_diff": err["M6 residual (v2)"].mean() - err[other].mean(),
                     "ci_lo": lo, "ci_hi": hi, "P(M6 better)": float(np.mean(np.array(diffs) < 0)),
                     "years_M6_better": int(sum(err["M6 residual (v2)"][oof.year == yy].mean() < err[other][oof.year == yy].mean()
                                                for yy in sorted(oof.year.unique()))), "n_years": int(oof.year.nunique())})
    out = pd.DataFrame(rows)
    out.to_csv(T / "p3_cv_bootstrap.csv", index=False)
    print(out.round(4).to_string(index=False))


WEATHER = ["rain_dep_pct", "log_rain_ratio", "rain_deficit", "rain_excess", "rainfed_x_dep", "t2m_anom", "tmax_anom",
           "tmin_winter_anom", "rh_anom", "srad_anom", "gwr_anom", "heat_excess", "clay_x_dep"]
SOIL = ["soil_ph", "soil_oc_pct", "soil_clay_pct"]
HISTDYN = ["momentum", "district_gap", "sd_log", "n_prev", "lag1_log_missing", "mean3_log_missing", "district_log_missing"]


def weather_ablation():
    """Does weather explain deviations from the historical baseline? Refit the selected M6 (ridge) on the
    tuning folds with feature groups removed. -> p3_m6_feature_group_ablation.csv"""
    from pramana.evaluation.temporal import TUNING_YEARS
    from pramana.models.forecasters import ResidualModel, add_history_stats, refill_history
    sel = json.loads((T / "p3_model_selection.json").read_text())["selected_M6"]
    d0 = add_history_stats(pd.read_csv(C.INTEGRATED))
    variants = {"full M6": [], "without weather": WEATHER, "without history dynamics": HISTDYN,
                "without soil": SOIL, "weather + soil only (no history dynamics)": HISTDYN,
                "baseline only (shrink 0)": None}
    errs = {k: [] for k in variants}
    ys = []
    for Y in TUNING_YEARS:
        m = d0["year"] <= Y
        dd = refill_history(d0[m], (d0["year"] <= Y - 1)[m])
        tr, te = dd[dd.year <= Y - 1], dd[dd.year == Y]
        ys.append(np.log(te["yield_t_ha"].to_numpy()))
        for name, drop in variants.items():
            if drop is None:
                errs[name].append(np.abs(te["mean3_log"].to_numpy() - ys[-1]))
                continue
            rm = ResidualModel(sel["base"], sel["learner"], sel["params"], sel["shrink"])
            rm.NUM = [c for c in ResidualModel.NUM if c not in drop]
            rm.fit(tr, interval_alphas=())
            errs[name].append(np.abs(rm.predict_log(te) - ys[-1]))
    rows = [{"variant": k, "MALE_tuning_years": float(np.concatenate(v).mean())} for k, v in errs.items()]
    out = pd.DataFrame(rows)
    out["gain_vs_baseline_only_pct"] = 100 * (1 - out["MALE_tuning_years"] / out.loc[out.variant == "baseline only (shrink 0)", "MALE_tuning_years"].iloc[0])
    out.to_csv(T / "p3_m6_feature_group_ablation.csv", index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
    weather_ablation()

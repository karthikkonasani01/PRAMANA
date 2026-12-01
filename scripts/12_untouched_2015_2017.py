"""Phase 7.2 - genuinely untouched temporal test: crop years 2015-2017 (never used for any decision).

Data (scripts/12a_extract_external.py): India Data Portal APY extract (DES) for yields; IMD sub-divisional
rainfall 1901-2017 for rainfall; NASA POWER only to crop year 2015 (the API is unreachable from the build
environment, so NASA-derived inputs are missing for 2016-2017 and are treated as missing evidence).
Rabi 2017 is excluded (needs Jan-Mar 2018 rainfall, not in the IMD file).

Systems are applied exactly as frozen: the deployed v2.1 engine (M6 trained 1997-2009, calibrated 2010-11,
thresholds from OOF 2004-2011) and the v1 engine. Evidence that is data rather than a learned parameter is
brought up to date as it would be in deployment: the Historical agent and the history features see all
official records before each case year (local file <= 2014, IDP 2015-2016). A second variant refits the
predictors on 1997-2014 with unchanged configurations ("updated deployment").

Outputs: reports/tables/p7_untouched_*.csv|json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pramana.serialization import load_model, save_model  # noqa: E402,F401
from pramana import config as C  # noqa: E402
from pramana.agents import HistoricalEvidenceAgent  # noqa: E402
from pramana.data.integrate import (_nasa_aligned, add_history_features, load_imd_state, load_nasa,  # noqa: E402
                                    load_pesticides_india, load_soil_state, season_window)
from pramana.evaluation.benchmark_eval import claim_metrics, pred_metrics  # noqa: E402
from pramana.evaluation.entry_errors import TYPES, corrupt  # noqa: E402
from pramana.models.forecasters import NaiveForecaster, add_history_stats, metrics  # noqa: E402
from pramana.models.yield_model import make_yield_model  # noqa: E402
from pramana.pipeline import Pramana  # noqa: E402

T = C.REPORTS / "tables"
EXT = C.ROOT / "data" / "external"
YEARS = (2015, 2016, 2017)


def state_name(s: str) -> str:
    s = s.replace(" And ", " and ")
    return {"The Dadra and Nagar Haveli and Daman and Diu": "Dadra and Nagar Haveli"}.get(s, s)


def idp_records(crops) -> tuple[pd.DataFrame, pd.DataFrame]:
    x = pd.read_csv(EXT / "idp_apy_8crops_1997_2017.csv")
    x["state"] = x["state_name"].map(state_name)
    x = x.dropna(subset=["production"])
    x = x[x["area"] > 0]
    dist = (x.groupby(["state", "crop", "season", "district_name", "year"], as_index=False)[["area", "production"]].sum()
            .rename(columns={"district_name": "district", "area": "area_ha", "production": "production_t"}))
    dist["yield_t_ha"] = dist["production_t"] / dist["area_ha"]
    dist["ceiling"] = dist["crop"].map(lambda c: crops[c]["yield_ceiling_t_ha"])
    dist["plausible_min"] = dist["crop"].map(lambda c: crops[c]["plausible_min_t_ha"])
    g = (x.groupby(["state", "crop", "season", "year"]).agg(area_ha=("area", "sum"), production_t=("production", "sum"),
                                                             n_districts=("district_name", "nunique")).reset_index())
    g["yield_t_ha"] = g["production_t"] / g["area_ha"]
    return g, dist


def main():
    crops = C.crop_config()["crops"]
    st = C.states_config()
    d = pd.read_csv(C.INTEGRATED)
    idp, idp_dist = idp_records(crops)

    # 1. consistency of the IDP copy with the project's own data on the overlap (state records 1997-2014)
    ov = d[["state", "crop", "season", "year", "yield_t_ha", "area_ha"]].merge(idp, on=["state", "crop", "season", "year"], suffixes=("", "_idp"))
    rel = (ov["yield_t_ha_idp"] / ov["yield_t_ha"] - 1).abs()
    overlap = {"keys_local": len(d), "keys_matched": len(ov), "yield_within_1pct": float((rel <= 0.01).mean()),
               "yield_within_5pct": float((rel <= 0.05).mean()), "area_within_1pct": float(((ov.area_ha_idp / ov.area_ha - 1).abs() <= 0.01).mean())}

    # 2. new state records 2015-2017 with the project's own filters
    new = idp[idp["year"].isin(YEARS)].copy()
    new = new[new["area_ha"] >= st["min_area_ha"]]
    lo = new["crop"].map(lambda c: crops[c]["plausible_min_t_ha"]); hi = new["crop"].map(lambda c: crops[c]["yield_ceiling_t_ha"])
    implaus = new[(new.yield_t_ha < lo) | (new.yield_t_ha > hi)]
    new = new[(new.yield_t_ha >= lo) & (new.yield_t_ha <= hi)].copy()
    new["window"] = [season_window(c, s) for c, s in zip(new["crop"], new["season"])]
    new = new[~((new["window"] == "RB") & (new["year"] == 2017))]          # Rabi 2017 needs Jan-Mar 2018
    new = new[new["state"].isin(d["state"].unique())]                        # same states as the project

    # 3. weather and soil exactly as in the integration (IMD 1901-2017 release; NASA to crop year 2015)
    imd, normals = load_imd_state(EXT / "raw" / "Sub_Division_IMD_2017.csv")
    imd_long = imd.melt(id_vars=["state", "year"], value_vars=["KH", "RB", "SM", "AN"], var_name="window", value_name="rain_season_mm")
    new = new.merge(imd_long, on=["state", "year", "window"], how="left")
    new = new.merge(imd[["state", "year", "AN", "AN_partial"]].rename(columns={"AN": "rain_annual_mm", "AN_partial": "rain_annual_partial"}), on=["state", "year"], how="left")
    nl = []
    for w in ["KH", "RB", "SM", "AN"]:
        t = normals[["state", f"{w}_mean", f"{w}_std"]].rename(columns={f"{w}_mean": "rain_normal_mm", f"{w}_std": "rain_normal_sd"})
        t["window"] = w
        nl.append(t)
    new = new.merge(pd.concat(nl), on=["state", "window"], how="left")
    new["rain_dep_pct"] = 100.0 * (new["rain_season_mm"] / new["rain_normal_mm"] - 1.0)
    nasa = load_nasa()
    new = new.merge(nasa, on=["state", "year"], how="left")
    al = pd.DataFrame([_nasa_aligned(r, w) if pd.notna(r.get("KH_T2M")) else {} for (_, r), w in zip(new.iterrows(), new["window"])], index=new.index)
    for c in ["t2m", "tmax", "rh", "srad", "gwr", "nasa_prec_season"]:
        new[c] = al[c] if c in al else np.nan
    new["tmin_winter"] = new.get("RB_TMIN_DJF", np.nan)
    new["t2m_annual"] = new.get("AN_T2M", np.nan)
    new = new.drop(columns=[c for c in nasa.columns if c not in ("state", "year")])
    new = new.merge(load_soil_state(), on="state", how="left").merge(load_pesticides_india(), on="year", how="left")
    new["split"] = "untouched"
    new["record_category"], new["record_issue"], new["record_trusted"] = "", "", True

    # 4. history features from all earlier official records (project data <= 2014, IDP 2015-2016)
    base_cols = [c for c in d.columns if c in new.columns]
    comb = pd.concat([d[base_cols], new[base_cols]], ignore_index=True)
    dist_all = idp_dist[idp_dist["year"] <= 2017]
    comb = add_history_features(comb, district=dist_all)
    comb = add_history_stats(comb)
    u = comb[comb["split"] == "untouched"].copy()
    u = u.merge(new[["state", "crop", "season", "year", "n_districts"]], on=["state", "crop", "season", "year"], how="left", suffixes=("", "_n"))

    # 5. predictors: frozen (trained <= 2009) and updated (trained <= 2014, same configuration)
    pr = Pramana.load(C.MODELS_DIR / "pramana_v2.joblib")
    pr1 = Pramana.load(C.MODELS_DIR / "pramana.joblib")
    tr09 = d[d.split == "train"]
    tr14 = add_history_stats(d) if "sd_log" not in d else d
    y = u["yield_t_ha"].to_numpy()
    preds = {"M0 crop mean": NaiveForecaster("crop_mean").fit(tr09).predict(u),
             "M1 persistence": NaiveForecaster("persistence").fit(tr09).predict(u),
             "M2 3-year mean": NaiveForecaster("mean3").fit(tr09).predict(u),
             "M5 enhanced (v1, frozen)": pr1.model.predict(u),
             "M6 residual (v2, frozen)": pr.model.predict(u),
             "M5 enhanced (refit <= 2014)": make_yield_model("enhanced").fit(tr14).predict(u),
             "M6 residual (refit <= 2014)": make_yield_model("residual").fit(tr14).predict(u)}
    pm = []
    for k, p in preds.items():
        pm.append({"model": k, "years": "2015-2017", **metrics(y, p)})
        for yy in YEARS:
            m = (u["year"] == yy).to_numpy()
            if m.any():
                pm.append({"model": k, "years": str(yy), **metrics(y[m], p[m])})
    PM = pd.DataFrame(pm)
    PM.to_csv(T / "p7_untouched_prediction_metrics.csv", index=False)

    # 6. verification with the deployed engines; Historical agent sees all records before each case year
    hist = comb[comb["year"] <= 2016][["crop", "state", "season", "year", "yield_t_ha"]]
    pr.agents["historical"] = HistoricalEvidenceAgent().fit(hist, district=dist_all[dist_all.year <= 2016])
    pr1.agents["historical"] = HistoricalEvidenceAgent().fit(hist, district=dist_all[dist_all.year <= 2016])
    cand = pr.candidates(u)
    tab = pr.agent_table(u, cand=cand)
    v2 = pr.engine_v2.score_table(tab)
    bundle = load_model(C.MODELS_DIR / "verifier_bundle_v2.joblib")
    ape = np.abs(cand["y_pred"].to_numpy() - y) / y
    lbl = np.where(ape <= 0.15, "reliable", np.where(ape > 0.30, "unreliable", "borderline"))
    vm = [{"verifier": "PRAMANA v2.1 (deployed)", **pred_metrics(v2.decision.to_numpy(), v2.risk.to_numpy(), lbl, ape)}]
    for key, name in (("V1", "v1 weighted ACS"), ("V3", "conformal only"), ("V2", "historical only"), ("V0", "no verification")):
        r_, dec = bundle.decide(key, tab)
        vm.append({"verifier": name, **pred_metrics(dec, r_, lbl, ape)})
    for yy in YEARS:
        m = (u["year"] == yy).to_numpy()
        vm.append({"verifier": f"PRAMANA v2.1 (deployed), {yy}", **pred_metrics(v2.decision.to_numpy()[m], v2.risk.to_numpy()[m], lbl[m], ape[m])})
    m15 = (u["year"] == 2015).to_numpy()
    VM = pd.DataFrame(vm)
    VM.to_csv(T / "p7_untouched_verification_metrics.csv", index=False)

    # 7. genuine reported yields and injected entry errors (same typology as the benchmark)
    rep = cand.copy(); rep["y_pred"] = y
    t_rep = pr.agent_table(u, cand=rep)
    d_rep = pr.engine_v2.score_table(t_rep).decision.to_numpy()
    rng = np.random.default_rng(1515)
    by_key = comb.set_index(["state", "season", "year", "crop"])["yield_t_ha"]
    keep, vals = [], []
    for k, (i, r) in enumerate(u.iloc[rng.permutation(len(u))].iterrows()):
        v = corrupt(r, TYPES[k % len(TYPES)], by_key, rng)
        if v is not None:
            keep.append(i); vals.append(v)
    ce = cand.loc[keep].copy(); ce["y_pred"] = vals
    d_err = pr.engine_v2.score_table(pr.agent_table(u.loc[keep], cand=ce)).decision.to_numpy()
    _, d_err_v1 = bundle.decide("V1", pr.agent_table(u.loc[keep], cand=ce))
    _, d_rep_v1 = bundle.decide("V1", t_rep)
    claims = pd.DataFrame([{"group": "genuine reported yields", "engine": "v2.1", **claim_metrics(d_rep)},
                           {"group": "genuine reported yields", "engine": "v1", **claim_metrics(d_rep_v1)},
                           {"group": "unit / entry errors", "engine": "v2.1", **claim_metrics(d_err)},
                           {"group": "unit / entry errors", "engine": "v1", **claim_metrics(d_err_v1)}])
    claims.to_csv(T / "p7_untouched_claims.csv", index=False)

    # clustered bootstrap (crop-state-season series) of the key differences
    from sklearn.metrics import roc_auc_score
    groups = list(u.reset_index(drop=True).groupby(["crop", "state", "season"]).indices.values())
    rng_b = np.random.default_rng(99)
    err = {k: np.abs(np.log(p) - np.log(y)) for k, p in preds.items()}
    r_v1, _ = bundle.decide("V1", tab); r_v3, _ = bundle.decide("V3", tab)
    risks = {"v2.1": v2.risk.to_numpy(), "v1": r_v1, "conformal": r_v3}
    bins = {"M6 frozen - M1 MALE": [], "M6 frozen - M2 MALE": [], "M6 frozen - M5 frozen MALE": [],
            "AUROC v2.1 - v1": [], "AUROC v2.1 - conformal only": []}
    fit = lbl != "borderline"; yb = (lbl == "unreliable").astype(int)
    for _ in range(2000):
        idx = np.concatenate([groups[i] for i in rng_b.integers(0, len(groups), len(groups))])
        bins["M6 frozen - M1 MALE"].append(err["M6 residual (v2, frozen)"][idx].mean() - err["M1 persistence"][idx].mean())
        bins["M6 frozen - M2 MALE"].append(err["M6 residual (v2, frozen)"][idx].mean() - err["M2 3-year mean"][idx].mean())
        bins["M6 frozen - M5 frozen MALE"].append(err["M6 residual (v2, frozen)"][idx].mean() - err["M5 enhanced (v1, frozen)"][idx].mean())
        j = idx[fit[idx]]
        a2 = roc_auc_score(yb[j], risks["v2.1"][j])
        bins["AUROC v2.1 - v1"].append(100 * (a2 - roc_auc_score(yb[j], risks["v1"][j])))
        bins["AUROC v2.1 - conformal only"].append(100 * (a2 - roc_auc_score(yb[j], risks["conformal"][j])))
    pd.DataFrame([{"comparison": k, "mean": float(np.mean(v)), "ci_lo": float(np.percentile(v, 2.5)),
                   "ci_hi": float(np.percentile(v, 97.5))} for k, v in bins.items()]).to_csv(T / "p7_untouched_bootstrap.csv", index=False)

    cov = (y >= cand["y_lo"].to_numpy()) & (y <= cand["y_hi"].to_numpy())
    info = {"records": len(u), "by_year": u["year"].value_counts().sort_index().to_dict(),
            "by_crop": u["crop"].value_counts().to_dict(), "states": int(u["state"].nunique()),
            "implausible_removed": len(implaus), "nasa_missing_share": float(u["t2m"].isna().mean()),
            "overlap_check_1997_2014": overlap, "interval80_coverage_pct": 100 * float(cov.mean()),
            "interval80_coverage_2015_pct": 100 * float(cov[m15].mean()),
            "labels": pd.Series(lbl).value_counts().to_dict()}
    (T / "p7_untouched_summary.json").write_text(json.dumps(info, indent=1, default=float))
    u.assign(y_pred=cand["y_pred"].to_numpy(), decision=v2.decision.to_numpy(), risk=v2.risk.to_numpy(), label=lbl).to_csv(
        T / "p7_untouched_cases.csv.gz", index=False)
    pd.set_option("display.width", 250)
    print(json.dumps(info, indent=1, default=float))
    print(PM[PM.years == "2015-2017"][["model", "n", "R2_pct", "MAE_t_ha", "MAPE_pct", "MdAPE_pct", "MALE"]].round(3).to_string(index=False))
    print(PM[PM.years != "2015-2017"].pivot(index="model", columns="years", values="MALE").round(3).to_string())
    print(VM[["verifier", "n", "AUROC_pct", "accept_pct", "review_pct", "flag_pct", "false_rejection_pct", "unreliable_among_accepted_pct",
              "flag_recall_pct", "MAPE_accepted_pct", "MAPE_all_pct"]].round(1).to_string(index=False))
    print(claims.round(1).to_string(index=False))
    print(pd.read_csv(T / "p7_untouched_bootstrap.csv").round(4).to_string(index=False))


if __name__ == "__main__":
    main()

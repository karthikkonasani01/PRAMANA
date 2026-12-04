"""v2.3 root-cause analysis of the v2.2 model-prediction verifier (no model is changed).

Inputs: models/pramana_v22.joblib (frozen risk model), reports/tables/v22/eval_pred.csv.gz (development, 2008-2017,
forward-chained) and reports/tables/v22_final/cases_pred.csv.gz (2018-2022, previously seen).
Outputs: reports/tables/v23/root_cause_*.csv and root_cause_summary.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pramana.engine.v22 import features_v22  # noqa: E402
from pramana.serialization import load_model  # noqa: E402

T = ROOT / "reports" / "tables"
OUT = T / "v23"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pr = load_model(ROOT / "models" / "pramana_v22.joblib")
    rm, s = pr.engine_v22.risk_model, pr.engine_v22.s
    F = pd.read_csv(T / "v22_final" / "cases_pred.csv.gz", low_memory=False)
    D = pd.read_csv(T / "v22" / "oof_cases.csv.gz", low_memory=False)
    F["ape"] = (F["y_pred"] / F["yield_t_ha"] - 1).abs()
    out = {}

    # 1. reproduce the reported metrics
    y = (F["ape"] > 0.3).to_numpy()
    d = F["v22_decision"].to_numpy()
    veto = F["v22_veto"].astype(str).isin(["True", "1", "1.0"]).to_numpy()
    r = rm.predict_risk(F)
    out["reproduced"] = {
        "risk_recomputed_max_abs_diff": float(np.max(np.abs(r - F["v22_risk"]))),
        "AUROC": 100 * roc_auc_score(y, np.where(veto, 1, r)), "AUPRC": 100 * average_precision_score(y, np.where(veto, 1, r)),
        "false_acceptance": 100 * ((d == "ACCEPT") & y).sum() / y.sum(),
        "false_rejection": 100 * ((d == "FLAG") & (F["ape"] <= 0.15)).sum() / (F["ape"] <= 0.15).sum(),
        "flag_recall": 100 * ((d == "FLAG") & y).sum() / y.sum(),
        "non_acceptance_recall": 100 * ((d != "ACCEPT") & y).sum() / y.sum(),
        "acceptance": 100 * (d == "ACCEPT").mean(), "unreliable_among_accepted": 100 * y[d == "ACCEPT"].mean(),
        "MAPE_accepted": 100 * F["ape"][d == "ACCEPT"].mean(),
        "unreliable_n": int(y.sum()), "unreliable_by_decision": pd.Series(d[y]).value_counts().to_dict(),
        "mean_risk": float(r.mean()), "event_rate": float(y.mean()), "tau_accept": s.tau_accept, "tau_flag": s.tau_flag}

    # 2. coefficients (standardised inputs) and feature shift dev -> final
    coef = pd.Series(rm.coefficients())
    Xd, Xf = features_v22(D), features_v22(F)
    shift = pd.DataFrame({"dev_mean": Xd.mean(), "dev_missing_share": Xd.isna().mean(), "final_mean": Xf.mean(),
                          "final_missing_share": Xf.isna().mean()})
    shift["coefficient_per_sd"] = coef.reindex(shift.index)
    # logit contribution relative to the development mean, after median filling (what the model actually sees)
    Zd = pd.DataFrame(rm._z(D)[:, : len(Xd.columns)], columns=Xd.columns)
    Zf = pd.DataFrame(rm._z(F)[:, : len(Xf.columns)], columns=Xf.columns)
    shift["mean_logit_contribution_dev"] = Zd.mean() * shift["coefficient_per_sd"]
    shift["mean_logit_contribution_final"] = Zf.mean() * shift["coefficient_per_sd"]
    shift["logit_change_final_minus_dev"] = shift["mean_logit_contribution_final"] - shift["mean_logit_contribution_dev"]
    shift.to_csv(OUT / "root_cause_feature_shift.csv")
    pd.concat([coef.rename("coefficient_per_sd")], axis=1).to_csv(OUT / "root_cause_coefficients.csv")

    # 3/4/5. same development cases with and without rainfall evidence (evidence removed, nothing invented)
    obs = D[D["in_rain_dep_pct"].notna()].copy()
    rem = obs.copy()
    rem["in_rain_dep_pct"] = np.nan
    rem["weather_stress"] = np.nan
    r_obs, r_rem = rm.predict_risk(obs), rm.predict_risk(rem)
    yo = (obs["ape"] > 0.3).to_numpy()
    out["rain_removal_dev"] = {
        "n": len(obs), "event_rate": float(yo.mean()), "mean_risk_with_rain": float(r_obs.mean()),
        "mean_risk_rain_removed": float(r_rem.mean()), "share_cases_risk_lowered": float((r_rem < r_obs).mean()),
        "median_relative_change": float(np.median(r_rem / r_obs - 1)),
        "accept_share_with_rain": float((r_obs <= s.tau_accept).mean()),
        "accept_share_rain_removed": float((r_rem <= s.tau_accept).mean()),
        "AUROC_with_rain": 100 * roc_auc_score(yo, r_obs), "AUROC_rain_removed": 100 * roc_auc_score(yo, r_rem),
        "unreliable_accepted_with_rain": float(((r_obs <= s.tau_accept) & yo).sum() / yo.sum()),
        "unreliable_accepted_rain_removed": float(((r_rem <= s.tau_accept) & yo).sum() / yo.sum())}
    miss = D[D["in_rain_dep_pct"].isna()]
    out["dev_rain_missing_subset"] = {"n": len(miss), "event_rate": float((miss["ape"] > 0.3).mean()),
                                      "years": sorted(miss["year"].unique().tolist())}

    # 6. calibration of the final risk by decile
    q = pd.qcut(r, 10, labels=False, duplicates="drop")
    pd.DataFrame({"decile": q, "risk": r, "y": y}).groupby("decile").agg(
        n=("y", "size"), mean_risk=("risk", "mean"), observed=("y", "mean")).to_csv(OUT / "root_cause_final_calibration.csv")

    # 7. correlated / redundant features (development)
    c = Xd.corr()
    pairs = [(a, b, float(c.loc[a, b])) for i, a in enumerate(c.columns) for b in c.columns[i + 1:] if abs(c.loc[a, b]) >= 0.6]
    pd.DataFrame(pairs, columns=["feature_a", "feature_b", "pearson_r"]).to_csv(OUT / "root_cause_correlations.csv", index=False)

    # 8. probability interpretation: three-class P(unreliable) vs unconditional event on development
    out["probability_interpretation"] = {"dev_mean_risk": float(rm.predict_risk(D).mean()), "dev_event_rate": float((D["ape"] > 0.3).mean()),
                                         "note": "in-sample on the risk model's own training cases"}

    # 9. why unreliable predictions were accepted
    acc_bad = F[(d == "ACCEPT") & y]
    out["accepted_unreliable"] = {
        "n": len(acc_bad), "risk_median": float(acc_bad["v22_risk"].median()), "risk_max": float(acc_bad["v22_risk"].max()),
        "share_risk_below_half_tau_accept": float((acc_bad["v22_risk"] <= s.tau_accept / 2).mean()),
        "median_n_prev": float(acc_bad["in_n_prev"].median()), "median_sd_log": float(acc_bad["in_sd_log"].median()),
        "share_interval_contains_actual": float(((acc_bad["yield_t_ha"] >= acc_bad["y_lo"]) & (acc_bad["yield_t_ha"] <= acc_bad["y_hi"])).mean()),
        "median_actual_over_pred": float((acc_bad["yield_t_ha"] / acc_bad["y_pred"]).median()),
        "share_actual_below_pred": float((acc_bad["yield_t_ha"] < acc_bad["y_pred"]).mean()),
        "by_crop": acc_bad["crop"].value_counts().to_dict(),
        "historical_warning_share": float(acc_bad["warn_historical"].astype(str).isin(["True", "1"]).mean())}
    # ranking vs calibration vs threshold: how would v2.2's ranking do with a threshold re-set to the same coverage as dev?
    dev_cov = 0.69
    tau_rank = np.quantile(r, dev_cov)
    acc_rank = r <= tau_rank
    out["ranking_vs_threshold"] = {
        "AUROC_dev_forward_chained": 78.59, "AUROC_final": out["reproduced"]["AUROC"],
        "final_false_acceptance_if_coverage_69pct": 100 * (acc_rank & y).sum() / y.sum(),
        "final_unreliable_among_accepted_if_coverage_69pct": 100 * y[acc_rank].mean()}
    (OUT / "root_cause_summary.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))
    print(shift.round(3).to_string())
    print(pd.read_csv(OUT / "root_cause_correlations.csv").round(2).to_string())


if __name__ == "__main__":
    main()

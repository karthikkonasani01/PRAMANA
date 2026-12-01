"""v2.2 Task 8 - ONE-TIME final evaluation on 2018-2022 (genuinely untouched), following FREEZE_v22.json.

    python scripts/26_v22_final_test.py --dry-run   # code check on development years 2016-2017 (no 2018+ data read)
    python scripts/26_v22_final_test.py             # the final test (refuses to run if any frozen file changed)

Steps
 1. Verify every SHA-256 in FREEZE_v22.json.
 2. Extract 2018-2022 for the 8 crops from the pinned IDP copy (SHA-checked) -> data/external/idp_apy_8crops_2018_2022.csv
 3. Build the panel to 2022 (history from earlier official years only; IMD rainfall missing from 2018).
 4. Predictions: frozen M6-H vs M1, M2 and the frozen v2.1 predictor; interval coverage.
 5. Verification: frozen v2.2 engine; comparators historical-only, conformal-only, single logistic and the frozen v2.1
    engine. Before each year Y the Historical agents use official records <= Y-1.
 6. Claims: genuine official yields and injected entry errors (seed 2218); simulated no-history region.
Outputs: reports/tables/v22_final/ (or v22_dryrun/)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pramana import config as C  # noqa: E402
from pramana.agents import HistoricalEvidenceAgent  # noqa: E402
from pramana.data.panel import EXT, build_panel, mask_unverified, panel_district  # noqa: E402
from pramana.evaluation.entry_errors import TYPES, corrupt  # noqa: E402
from pramana.models.forecasters import metrics  # noqa: E402
from pramana.serialization import load_model  # noqa: E402

RAW = EXT / "raw" / "crop-wise-area-production-yield.csv"
RAW_SHA = "fe10fbf129b3501bbb3d282c7600402a8ed7248c116f2cc9428bc2b573d1d4a9"
CROPS = {"Rice": "Rice", "Wheat": "Wheat", "Maize": "Maize", "Potato": "Potato", "Sweet Potato": "Sweet potato",
         "Jowar": "Sorghum", "Soyabean": "Soybean", "Tapioca": "Cassava"}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify_freeze():
    fz = json.loads((ROOT / "FREEZE_v22.json").read_text())
    bad = [f for f, h in fz["sha256"].items() if not (ROOT / f).exists() or sha(ROOT / f) != h]
    if bad:
        sys.exit("FROZEN FILES CHANGED - final test refused:\n  " + "\n  ".join(bad))
    return fz


def extract_final() -> Path:
    if sha(RAW) != RAW_SHA:
        sys.exit("IDP raw copy differs from the pinned version")
    d = pd.read_csv(RAW, low_memory=False)
    d = d[d["crop_name"].isin(CROPS) & (d["season"] != "Total")].copy()
    d["crop"] = d["crop_name"].map(CROPS)
    d["year"] = d["year"].astype(str).str[:4].astype(int)
    d = d[(d["year"] >= 2018) & (d["year"] <= 2022)]
    assert set(d["area_unit"]) == {"Hectare"} and set(d["production_unit"]) == {"Tonnes"}
    p = EXT / "idp_apy_8crops_2018_2022.csv"
    d[["year", "state_name", "district_name", "crop", "season", "area", "production"]].to_csv(p, index=False)
    return p


def label(ape):
    return np.where(ape <= 0.15, "reliable", np.where(ape > 0.30, "unreliable", "borderline"))


def op(dec, ape):
    dec, ape = np.asarray(dec), np.asarray(ape, float)
    acc, flag = dec == "ACCEPT", dec == "FLAG"
    rel, unrel = ape <= 0.15, ape > 0.30
    tp = (flag & unrel).sum()
    prec, rec = tp / max(flag.sum(), 1), tp / max(unrel.sum(), 1)
    return {"n": len(dec), "accept_pct": 100 * acc.mean(), "review_pct": 100 * (dec == "REVIEW").mean(),
            "flag_pct": 100 * flag.mean(), "false_rejection_pct": 100 * (flag & rel).sum() / max(rel.sum(), 1),
            "false_acceptance_pct": 100 * (acc & unrel).sum() / max(unrel.sum(), 1),
            "unreliable_among_accepted_pct": 100 * unrel[acc].mean() if acc.any() else np.nan,
            "flag_precision_pct": 100 * prec, "flag_recall_pct": 100 * rec,
            "flag_F1_pct": 100 * (2 * prec * rec / (prec + rec) if prec + rec else 0.0),
            "non_acceptance_recall_pct (FLAG or REVIEW)": 100 * (~acc & unrel).sum() / max(unrel.sum(), 1),
            "MAPE_accepted_pct": 100 * ape[acc].mean() if acc.any() else np.nan, "MAPE_all_pct": 100 * ape.mean()}


def ece(y, p, bins=10):
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    return float(sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any()))


def cluster_boot(keys, fn, B=2000, seed=2226):
    rng = np.random.default_rng(seed)
    codes = pd.factorize(keys)[0]
    groups = [np.where(codes == g)[0] for g in range(codes.max() + 1)]
    out = []
    for _ in range(B):
        idx = np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])
        v = fn(idx)
        if v is not None:
            out.append(v)
    out = np.array(out)
    return float(out.mean()), float(np.quantile(out, 0.025)), float(np.quantile(out, 0.975))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    fz = verify_freeze()
    if a.dry_run:
        years, out = [2016, 2017], C.REPORTS / "tables" / "v22_dryrun"
        full = build_panel(2017)
    else:
        years, out = fz["protocol"]["final_test_years"], C.REPORTS / "tables" / "v22_final"
        p = extract_final()
        full = build_panel(2022, extracts=[EXT / "idp_apy_8crops_1997_2017.csv", p])
        dev = pd.read_csv(C.ROOT / "data" / "processed" / "panel_v22_dev_1997_2017.csv.gz")
        k = ["state", "crop", "season", "year"]
        chk = full[full.year <= 2017].merge(dev[k + ["yield_t_ha", "mean3_log"]], on=k, suffixes=("", "_dev"))
        assert len(chk) == len(dev) and np.allclose(chk["yield_t_ha"], chk["yield_t_ha_dev"])
    out.mkdir(parents=True, exist_ok=True)
    masked = mask_unverified(full)
    lastyear = max(years)
    dist = panel_district(2017) if a.dry_run else panel_district(lastyear, [EXT / "idp_apy_8crops_1997_2017.csv", EXT / "idp_apy_8crops_2018_2022.csv"])
    pr = load_model(C.MODELS_DIR / "pramana_v22.joblib")
    pr21 = load_model(C.MODELS_DIR / "pramana_v2.joblib")
    by_key = masked.set_index(["state", "season", "year", "crop"])["yield_t_ha"]
    rng = np.random.default_rng(2218)
    meta = ["state", "crop", "season", "year", "yield_t_ha", "n_prev", "rain_missing"]
    P, P21, CL, CL21, ER, ER21, NH = [], [], [], [], [], [], []
    for Y in years:
        te = masked[masked.year == Y].copy()
        te21 = full[full.year == Y].copy()
        hist = masked[masked.year <= Y - 1]
        for p_, h_ in ((pr, hist), (pr21, full[full.year <= Y - 1])):
            p_.agents["historical"] = HistoricalEvidenceAgent().fit(h_, district=dist[dist.year <= Y - 1])
        cand = pr.candidates(te)
        tab = pr.agent_table(te, cand=cand)
        sc = pr.engine_v22.score_table(tab)
        t = pd.concat([te[meta], tab, sc.add_prefix("v22_")], axis=1)
        t["interval_calibrated"] = cand["interval_calibrated"].astype(float).to_numpy()
        P.append(t)
        c21 = pr21.candidates(te21)
        tab21 = pr21.agent_table(te21, cand=c21)
        P21.append(pd.concat([te21[meta], tab21, pr21.engine_v2.score_table(tab21).add_prefix("v21_")], axis=1))
        # genuine official yields as claims
        for p_, tt, cc, sink, eng in ((pr, te, cand, CL, "v22"), (pr21, te21, c21, CL21, "v21")):
            cl = cc.copy(); cl["y_pred"] = tt["yield_t_ha"].to_numpy()
            tb = p_.agent_table(tt, cand=cl)
            s_ = (p_.engine_v22 if eng == "v22" else p_.engine_v2).score_table(tb)
            sink.append(pd.concat([tt[meta], tb, s_.add_prefix(f"{eng}_")], axis=1))
        # injected entry errors (same corrupted values for both engines)
        keep, vals, kinds = [], [], []
        for kk, (i, r) in enumerate(te.iloc[rng.permutation(len(te))].iterrows()):
            ty = TYPES[kk % len(TYPES)]
            v = corrupt(r, ty, by_key, rng)
            if v is not None:
                keep.append(i); vals.append(v); kinds.append(ty)
        ce = cand.loc[keep].copy(); ce["y_pred"] = vals
        tb = pr.agent_table(te.loc[keep], cand=ce)
        e = pd.concat([te.loc[keep, meta], tb, pr.engine_v22.score_table(tb).add_prefix("v22_")], axis=1)
        e["error_type"] = kinds
        ER.append(e)
        k21 = [i for i in keep if i in te21.index]
        if k21:
            ce21 = c21.loc[k21].copy(); ce21["y_pred"] = [vals[keep.index(i)] for i in k21]
            tb21 = pr21.agent_table(te21.loc[k21], cand=ce21)
            ER21.append(pd.concat([te21.loc[k21, meta], tb21, pr21.engine_v2.score_table(tb21).add_prefix("v21_")], axis=1))
        # simulated no-history region
        nh = te.copy()
        tr = masked[masked.year <= 2015]
        cm = np.log(tr["yield_t_ha"]).groupby(tr["crop"]).mean()
        for c_ in ("lag1_log", "mean3_log", "district_log", "trend_log"):
            nh[c_] = nh["crop"].map(cm)
        nh[["lag1_log_missing", "mean3_log_missing", "district_log_missing"]] = 1
        nh["n_prev"], nh["sd_log"] = 0, np.nan
        nh["state"] = "Unseen region (" + nh["state"] + ")"
        cn = pr.candidates(nh)
        tb = pr.agent_table(nh, cand=cn)
        NH.append(pd.concat([nh[meta], tb, pr.engine_v22.score_table(tb).add_prefix("v22_")], axis=1))
        print(f"Y={Y}: {len(te)} records", flush=True)

    P, P21, CL, CL21, ER, NH = (pd.concat(x) for x in (P, P21, CL, CL21, ER, NH))
    ER21 = pd.concat(ER21) if ER21 else pd.DataFrame()
    for nm, x in (("pred", P), ("pred_v21", P21), ("claims", CL), ("claims_v21", CL21), ("errors", ER),
                  ("errors_v21", ER21), ("nohist", NH)):
        x.to_csv(out / f"cases_{nm}.csv.gz", index=False)
    P["ape"] = (P["y_pred"] / P["yield_t_ha"] - 1).abs()
    P21["ape"] = (P21["y_pred"] / P21["yield_t_ha"] - 1).abs()
    y = P["yield_t_ha"].to_numpy()

    # ---- 4. predictions (same records)
    preds = {"M6-H (v2.2, frozen)": P["y_pred"].to_numpy(), "M1 persistence": np.exp(P["in_lag1_log"]).to_numpy(),
             "M2 3-year mean": np.exp(P["in_mean3_log"]).to_numpy()}
    v21 = P21.set_index(["state", "crop", "season", "year"])["y_pred"]
    preds["M6 v2.1 (frozen)"] = v21.reindex(pd.MultiIndex.from_frame(P[["state", "crop", "season", "year"]])).to_numpy()
    pm = []
    for k_, p_ in preds.items():
        pm.append({"model": k_, "years": f"{min(years)}-{max(years)}", **metrics(y, p_)})
        for yy in years:
            m = (P["year"] == yy).to_numpy()
            pm.append({"model": k_, "years": str(yy), **metrics(y[m], p_[m])})
    pd.DataFrame(pm).to_csv(out / "prediction_metrics.csv", index=False)
    keys = (P["state"] + "_" + P["year"].astype(str)).to_numpy()
    ale = {k_: np.abs(np.log(p_ / y)) for k_, p_ in preds.items()}
    bt = []
    for ref in ("M1 persistence", "M2 3-year mean", "M6 v2.1 (frozen)"):
        mean, lo, hi = cluster_boot(keys, lambda i: float(np.mean(ale["M6-H (v2.2, frozen)"][i] - ale[ref][i])))
        bt.append({"comparison": f"M6-H minus {ref}", "MALE_diff": mean, "ci_lo": lo, "ci_hi": hi})
    pd.DataFrame(bt).to_csv(out / "prediction_bootstrap.csv", index=False)

    # ---- interval coverage
    cov = (y >= P["y_lo"]) & (y <= P["y_hi"])
    P["covered"] = cov.to_numpy()
    P["hist_class"] = np.where(P["n_prev"] >= 3, "3+ earlier records", "<3 earlier records")
    ic = [{"group": "all", "n": len(P), "coverage": cov.mean(), "median_rel_width": P["rel_width"].median()}]
    for col in ("year", "crop", "hist_class", "interval_calibrated"):
        for v, g in P.groupby(col):
            ic.append({"group": f"{col}={v}", "n": len(g), "coverage": g["covered"].mean(), "median_rel_width": g["rel_width"].median()})
    cov21 = ((P21["yield_t_ha"] >= P21["y_lo"]) & (P21["yield_t_ha"] <= P21["y_hi"]))
    ic.append({"group": "v2.1 interval (frozen, CQR)", "n": len(P21), "coverage": cov21.mean(), "median_rel_width": P21["rel_width"].median()})
    pd.DataFrame(ic).to_csv(out / "interval_coverage.csv", index=False)

    # ---- 5. verification of predictions
    ev = (P["ape"] > 0.3).astype(int).to_numpy()
    core = ((P["ape"] <= 0.15) | (P["ape"] > 0.3)).to_numpy()
    veto = P["v22_veto"].astype(bool).to_numpy()
    scores = {"v2.2 engine score (vetoes + risk)": np.where(veto, 1.0, P["v22_risk"]),
              "single logistic (v2.2 risk model alone)": P["v22_risk"].to_numpy(),
              "historical-only": (1 - P["s_historical"]).fillna(0.5).to_numpy(),
              "conformal-only (interval width)": P["rel_width"].to_numpy()}
    vr = []
    for k_, s_ in scores.items():
        vr.append({"verifier": k_, "AUROC_all_pct": 100 * roc_auc_score(ev, s_), "AUPRC_all_pct": 100 * average_precision_score(ev, s_),
                   "AUROC_reliable_vs_unreliable_pct": 100 * roc_auc_score(ev[core], s_[core])})
    ev21 = (P21["ape"] > 0.3).astype(int).to_numpy()
    s21 = np.where(P21["v21_veto"].astype(bool), 1.0, P21["v21_risk"])
    vr.append({"verifier": "v2.1 engine score (own predictor)", "AUROC_all_pct": 100 * roc_auc_score(ev21, s21),
               "AUPRC_all_pct": 100 * average_precision_score(ev21, s21),
               "AUROC_reliable_vs_unreliable_pct": 100 * roc_auc_score(ev21[((P21.ape <= .15) | (P21.ape > .3)).to_numpy()],
                                                                    s21[((P21.ape <= .15) | (P21.ape > .3)).to_numpy()])})
    pd.DataFrame(vr).to_csv(out / "verification_scores.csv", index=False)
    r = P["v22_risk"].to_numpy()
    pd.DataFrame([{"risk_model": "v2.2 three-class", "event_rate": ev.mean(), "mean_predicted": r.mean(),
                   "brier": brier_score_loss(ev, r), "ECE_10bins": ece(ev, r)}]).to_csv(out / "risk_calibration.csv", index=False)
    vb = []
    for k_ in ("historical-only", "conformal-only (interval width)", "single logistic (v2.2 risk model alone)"):
        def f(i, k_=k_):
            if ev[i].min() == ev[i].max():
                return None
            return 100 * (roc_auc_score(ev[i], scores["v2.2 engine score (vetoes + risk)"][i]) - roc_auc_score(ev[i], scores[k_][i]))
        mean, lo, hi = cluster_boot(keys, f)
        vb.append({"comparison": f"v2.2 minus {k_}", "AUROC_diff_points": mean, "ci_lo": lo, "ci_hi": hi})
    pd.DataFrame(vb).to_csv(out / "verification_bootstrap.csv", index=False)
    eng = [{"engine": "v2.2 (frozen)", **op(P["v22_decision"], P["ape"])},
           {"engine": "v2.1 (frozen, own predictor)", **op(P21["v21_decision"], P21["ape"])}]
    for nm, x, col in (("genuine official yields", CL, "v22_decision"), ("injected entry errors", ER, "v22_decision"),
                       ("no local history", NH, "v22_decision")):
        eng[0].update({f"{nm} {d.lower()}_pct": 100 * (x[col] == d).mean() for d in ("ACCEPT", "REVIEW", "FLAG")})
    for nm, x in (("genuine official yields", CL21), ("injected entry errors", ER21)):
        if len(x):
            eng[1].update({f"{nm} {d.lower()}_pct": 100 * (x["v21_decision"] == d).mean() for d in ("ACCEPT", "REVIEW", "FLAG")})
    E = pd.DataFrame(eng)
    E.to_csv(out / "engine_metrics.csv", index=False)
    pd.crosstab(ER["error_type"], ER["v22_decision"], normalize="index").mul(100).to_csv(out / "entry_errors_by_type.csv")
    rc = []
    order = np.argsort(scores["v2.2 engine score (vetoes + risk)"], kind="stable")
    for c_ in np.arange(0.1, 1.01, 0.1):
        acc = np.zeros(len(P), bool); acc[order[: int(round(c_ * len(P)))]] = True
        rc.append({"coverage": round(c_, 1), "unreliable_among_accepted_pct": 100 * ev[acc].mean(),
                   "MAPE_accepted_pct": 100 * P["ape"].to_numpy()[acc].mean()})
    pd.DataFrame(rc).to_csv(out / "risk_coverage.csv", index=False)
    print(pd.DataFrame(pm)[lambda d: d.years.str.contains("-")].round(4).to_string())
    print(pd.DataFrame(vr).round(2).to_string())
    print(E.round(2).T.to_string())


if __name__ == "__main__":
    main()

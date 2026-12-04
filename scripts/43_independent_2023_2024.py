"""Final validation cycle - ONE-TIME independent evaluation on official 2023-24 and 2024-25 state yields.

Pre-registration: this script, the selection result (reports/tables/final/selection.json: v2.3 retained) and
FREEZE_release_v23.json were committed and tagged `final-validation-prereg` BEFORE this script was first run.
Nothing is tuned here; the frozen v2.3 release (models/pramana_v23.joblib: M6-H, conformal interval, agents,
v2.3 verifier, v2.2 claim rule) is applied as is. The script refuses to run if any frozen file changed.

Records: the 66 (state, crop, season) series whose UPAg yields match the panel on 2018-2022
(scripts/42; data/external/upag/upag_compatible_2023_2024.csv). Year 2023 = agricultural year 2023-24.
History (lags, 3-year mean, trend, volatility) uses official records of earlier years only: DES district APY to
2022 and, for 2024 records, the UPAg 2023 state yield of the same series. District expectations need district
records of the previous year: available for 2023 (2022 districts), NOT for 2024 (no 2023 district file) - 2024
records therefore fall back to the 3-year mean with district_log_missing = 1 (as the frozen code does). Rainfall:
the frozen configuration uses the IMD sub-divisional series, which ends in 2017, so rainfall is missing exactly as in
the 2018-2022 test; the v2.3 verifier does not use rainfall.

Outputs: reports/tables/final/independent_*.csv, independent_summary.json
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pramana import config as C  # noqa: E402
from pramana.agents import HistoricalEvidenceAgent  # noqa: E402
from pramana.data.integrate import add_history_features  # noqa: E402
from pramana.data.panel import EXT, build_panel, mask_unverified, panel_district  # noqa: E402
from pramana.evaluation.entry_errors import TYPES, corrupt  # noqa: E402
from pramana.models.forecasters import add_history_stats  # noqa: E402
from pramana.serialization import load_model  # noqa: E402

OUT = ROOT / "reports" / "tables" / "final"
EXTRACTS = [EXT / "idp_apy_8crops_1997_2017.csv", EXT / "idp_apy_8crops_2018_2022.csv"]
FROZEN_PREFIXES = ("models/", "configs/", "pramana/")


def verify_freeze():
    fz = json.loads((ROOT / "FREEZE_release_v23.json").read_text())["sha256"]
    bad = [f for f, h in fz.items() if f.startswith(FROZEN_PREFIXES)
           and hashlib.sha256((ROOT / f).read_bytes()).hexdigest() != h]
    if bad:
        sys.exit(f"frozen files changed: {bad[:5]}")
    return len([f for f in fz if f.startswith(FROZEN_PREFIXES)])


def build_records():
    full = build_panel(2022, extracts=EXTRACTS)
    new = pd.read_csv(ROOT / "data" / "external" / "upag" / "upag_compatible_2023_2024.csv")
    last = full[full.year <= 2022].sort_values("year").groupby(["state", "crop", "season"]).tail(1)
    rows = []
    for r in new.itertuples():
        base = last[(last.state == r.state) & (last.crop == r.crop) & (last.season == r.season)]
        if base.empty:
            continue
        b = base.iloc[0].copy()
        for c in full.columns:                       # nothing measured for the new year except the yield
            if c not in ("state", "crop", "season", "window", "split") and not c.startswith("soil_"):
                b[c] = np.nan
        b["year"], b["yield_t_ha"], b["split"] = int(r.year), float(r.upag_yield_t_ha), "new"
        b["source"] = "UPAg (DA&FW) state estimate"
        b["record_trusted"], b["record_category"], b["record_issue"] = True, "", ""
        rows.append(b)
    add = pd.DataFrame(rows)
    comb = pd.concat([full, add], ignore_index=True)
    dist = panel_district(2022, EXTRACTS)
    hist_cols = add_history_features(comb, district=dist[dist.year <= 2022])
    hist_cols = add_history_stats(hist_cols)
    out = hist_cols[hist_cols.year >= 2023].copy()
    out["rain_missing"] = 1
    return full, out, dist


def ece(y, p, bins=10):
    edges = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    return float(sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean() for b in np.unique(idx)))


def pred_metrics(y, p):
    ape = np.abs(p / y - 1)
    return {"n": len(y), "R2_pct": 100 * (1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()),
            "MAPE_pct": 100 * ape.mean(), "MdAPE_pct": 100 * np.median(ape), "MAE_t_ha": float(np.abs(y - p).mean()),
            "RMSE_t_ha": float(np.sqrt(((y - p) ** 2).mean())), "share_APE_gt_30_pct": 100 * (ape > 0.3).mean()}


def ver_metrics(t):
    ape = t["ape"].to_numpy()
    y, rel = ape > 0.3, ape <= 0.15
    d = t["decision"].to_numpy()
    acc, fl = d == "ACCEPT", d == "FLAG"
    score = np.where(t["veto"].to_numpy(), 1.0, t["risk"].to_numpy())
    return {"n": len(t), "unreliable": int(y.sum()),
            "AUROC": 100 * roc_auc_score(y, score) if 0 < y.sum() < len(y) else np.nan,
            "AUPRC": 100 * average_precision_score(y, score) if y.sum() else np.nan,
            "coverage_pct": 100 * acc.mean(), "flag_pct": 100 * fl.mean(),
            "false_acceptance_pct": 100 * (acc & y).sum() / y.sum() if y.sum() else np.nan,
            "non_acceptance_recall_pct": 100 * (~acc & y).sum() / y.sum() if y.sum() else np.nan,
            "flag_recall_pct": 100 * (fl & y).sum() / y.sum() if y.sum() else np.nan,
            "false_rejection_pct": 100 * (fl & rel).sum() / max(rel.sum(), 1),
            "accepted_MAPE_pct": 100 * ape[acc].mean() if acc.any() else np.nan,
            "unreliable_among_accepted_pct": 100 * y[acc].mean() if acc.any() else np.nan,
            "mean_calibrated_risk": float(t["risk"].mean()), "observed_unreliable_rate": float(y.mean()),
            "ECE": ece(y.astype(float), t["risk"].to_numpy(), bins=5)}


def boot(t, fn, keys, B=2000, seed=2318):
    cl = pd.factorize(t["state"] + "_" + t["year"].astype(str))[0]
    groups = [np.where(cl == g)[0] for g in range(cl.max() + 1)]
    rng = np.random.default_rng(seed)
    acc = {k: [] for k in keys}
    for _ in range(B):
        idx = np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])
        m = fn(t.iloc[idx])
        for k in keys:
            acc[k].append(m[k])
    return {k: (float(np.nanquantile(v, 0.025)), float(np.nanquantile(v, 0.975))) for k, v in acc.items()}


def main():
    nfz = verify_freeze()
    OUT.mkdir(parents=True, exist_ok=True)
    full, new, dist = build_records()
    pr = load_model(C.MODELS_DIR / "pramana_v23.joblib")
    masked_hist = mask_unverified(pd.concat([full, new], ignore_index=True))
    meta = ["state", "crop", "season", "year", "yield_t_ha", "n_prev", "district_log_missing"]
    P, CL, ER = [], [], []
    rng = np.random.default_rng(2318)
    for Y in (2023, 2024):
        te = mask_unverified(new[new.year == Y]).copy()
        te.index = range(len(te))
        hist = masked_hist[masked_hist.year <= Y - 1]
        pr.agents["historical"] = HistoricalEvidenceAgent().fit(hist, district=dist[dist.year <= Y - 1])
        cand = pr.candidates(te)
        tab = pr.agent_table(te, cand=cand)
        tab["interval_calibrated"] = cand["interval_calibrated"].astype(float).to_numpy()
        sc = pr.engine_v23.score_table(tab)
        t = pd.concat([te[meta], tab, sc.add_prefix("v23_")], axis=1)
        P.append(t)
        cl = cand.copy(); cl["y_pred"] = te["yield_t_ha"].to_numpy()
        tb = pr.agent_table(te, cand=cl); tb["candidate_is_claim"] = True
        tb["interval_calibrated"] = cand["interval_calibrated"].astype(float).to_numpy()
        CL.append(pd.concat([te[meta], tb, pr.engine_v23.score_table(tb).add_prefix("v23_")], axis=1))
        by_key = masked_hist.set_index(["state", "season", "year", "crop"])["yield_t_ha"]
        keep, vals, kinds = [], [], []
        for kk, (i, r) in enumerate(te.iloc[rng.permutation(len(te))].iterrows()):
            ty = TYPES[kk % len(TYPES)]
            v = corrupt(r, ty, by_key, rng)
            if v is not None:
                keep.append(i); vals.append(v); kinds.append(ty)
        ce = cand.loc[keep].copy(); ce["y_pred"] = vals
        te2 = te.loc[keep]
        tb = pr.agent_table(te2, cand=ce); tb["candidate_is_claim"] = True
        tb["interval_calibrated"] = ce["interval_calibrated"].astype(float).to_numpy()
        e = pd.concat([te2[meta], tb, pr.engine_v23.score_table(tb).add_prefix("v23_")], axis=1)
        e["error_type"] = kinds
        ER.append(e)
    P, CL, ER = pd.concat(P, ignore_index=True), pd.concat(CL, ignore_index=True), pd.concat(ER, ignore_index=True)
    for nm, x in (("pred", P), ("claims", CL), ("errors", ER)):
        x.to_csv(OUT / f"independent_cases_{nm}.csv.gz", index=False)
    P["ape"] = (P["y_pred"] / P["yield_t_ha"] - 1).abs()
    V = pd.DataFrame({"state": P["state"], "year": P["year"], "ape": P["ape"], "risk": P["v23_risk"],
                      "decision": P["v23_decision"], "veto": P["v23_veto"].astype(bool)})
    summ = {"frozen_files_checked": nfz, "records": {str(y): int((P.year == y).sum()) for y in (2023, 2024)},
            "district_expectation_available_pct": {str(y): float(100 * (1 - P.loc[P.year == y, "in_district_log_missing"].mean()))
                                                    for y in (2023, 2024)}}
    rows = []
    for lab, g in (("2023-24", P[P.year == 2023]), ("2024-25", P[P.year == 2024]), ("pooled", P)):
        y = g["yield_t_ha"].to_numpy()
        for mname, p in (("M6-H (frozen)", g["y_pred"].to_numpy()), ("M1 persistence", np.exp(g["in_lag1_log"]).to_numpy()),
                         ("M2 3-year mean", np.exp(g["in_mean3_log"]).to_numpy())):
            rows.append({"period": lab, "model": mname, **pred_metrics(y, p)})
        rows.append({"period": lab, "model": "conformal interval coverage",
                     "coverage_pct": 100 * float(((g["yield_t_ha"] >= g["y_lo"]) & (g["yield_t_ha"] <= g["y_hi"])).mean()),
                     "n": len(g)})
    pd.DataFrame(rows).to_csv(OUT / "independent_prediction.csv", index=False)
    vr = []
    for lab, g in (("2023-24", V[V.year == 2023]), ("2024-25", V[V.year == 2024]), ("pooled", V)):
        m = ver_metrics(g)
        ci = boot(g.reset_index(drop=True), ver_metrics, ["AUROC", "false_acceptance_pct", "coverage_pct", "false_rejection_pct"]) \
            if m["unreliable"] >= 3 else {}
        vr.append({"period": lab, **m, **{f"{k}_CI95": f"{a:.1f}-{b:.1f}" for k, (a, b) in ci.items()}})
    pd.DataFrame(vr).to_csv(OUT / "independent_verification.csv", index=False)
    c = []
    for lab, g in (("genuine official yields as claims", CL), ("injected entry errors", ER)):
        d = g["v23_decision"]
        c.append({"claims": lab, "n": len(g), "accept_pct": 100 * (d == "ACCEPT").mean(), "review_pct": 100 * (d == "REVIEW").mean(),
                  "flag_pct": 100 * (d == "FLAG").mean()})
    pd.DataFrame(c).to_csv(OUT / "independent_claims.csv", index=False)
    (OUT / "independent_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))
    print(pd.DataFrame(rows).round(2).to_string())
    print(pd.DataFrame(vr).round(2).T.to_string())
    print(pd.DataFrame(c).round(2).to_string())


if __name__ == "__main__":
    main()

"""Phase 6b - evaluate every verifier (V0-V8) on the FROZEN independent benchmark.

Nothing here is fitted: the v2 predictor, the agents, the verifier bundle (thresholds from OOF 2004-2011)
and the benchmark file are all frozen beforehand. The benchmark SHA-256 is checked against FROZEN.json.
The v1 synthetic contradictions (built from PRAMANA's own thresholds) are evaluated separately as
software-level rule verification (category S) and never pooled with real cases.

Outputs: reports/tables/p6_*.csv|json, reports/figures/p6_*.png
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pramana.serialization import load_model, save_model  # noqa: E402,F401
from pramana import config as C  # noqa: E402
from pramana.agents import HistoricalEvidenceAgent  # noqa: E402
from pramana.data.district import load_district  # noqa: E402
from pramana.engine import VerificationEngine  # noqa: E402
from pramana.evaluation.scenarios import build_scenarios  # noqa: E402
from pramana.evaluation.verifiers import NAMES, AGENT_LIST  # noqa: E402
from pramana.pipeline import Pramana  # noqa: E402
from pramana.evaluation.benchmark_eval import (F_SCEN, HIST_IN, SOIL_IN, WEATHER_IN, claim_metrics, empty_hist,  # noqa: E402
                                               load_benchmark, pred_metrics, table_for)

T, F = C.REPORTS / "tables", C.REPORTS / "figures"
def main():
    d = pd.read_csv(C.INTEGRATED)
    b, rows, cands = load_benchmark(d)
    pr = Pramana.load(C.MODELS_DIR / "pramana_v2.joblib")
    bundle = load_model(C.MODELS_DIR / "verifier_bundle_v2.joblib")

    tables = {}
    # standard evaluation (all categories except F and G2 special handling)
    std = b.index[~b.category.isin(["F"]) & (b.subcategory != "G2_no_local_history")]
    t, act = table_for(pr, rows.loc[std], cands.loc[std])
    tables["std"] = (t, act)
    # G2: Historical agent fitted without the held-out state (no local history at all)
    g2 = b.index[b.subcategory == "G2_no_local_history"]
    hist_all = d[d.split.isin(["train", "validation"])]
    dist = load_district()
    parts = []
    for state, idx in b.loc[g2].groupby("state").groups.items():
        ha = HistoricalEvidenceAgent().fit(hist_all[hist_all.state != state], district=dist[dist.state != state])
        tt, _ = table_for(pr, rows.loc[idx], cands.loc[idx], hist_agent=ha)
        parts.append(tt)
    tables["G2"] = (pd.concat(parts), AGENT_LIST)
    # F: evidence withdrawn
    for scen, (drop_in, inactive) in F_SCEN.items():
        idx = b.index[(b.category == "F") & (b.subcategory == scen)]
        rr = rows.loc[idx].copy()
        if "weather" in drop_in:
            rr[WEATHER_IN] = np.nan
        if "soil" in drop_in:
            rr[SOIL_IN] = np.nan
        ha = None
        if "history" in drop_in:
            rr[HIST_IN] = np.nan
            rr[["lag1_log_missing", "mean3_log_missing", "district_log_missing"]] = 1.0
            rr["n_prev"] = 0
            ha = empty_hist(pr)
        tt, act = table_for(pr, rr, cands.loc[idx], inactive=inactive, hist_agent=ha)
        tables[f"F:{scen}"] = (tt, act)

    # decisions of every verifier
    res = []
    dec_store = {}
    for tk, (tt, act) in tables.items():
        for key in NAMES:
            risk, dec = bundle.decide(key, tt, active=act)
            dec_store[(tk, key)] = pd.DataFrame({"risk": risk, "decision": dec}, index=tt.index)
    alldec = {key: pd.concat([dec_store[(tk, key)] for tk in tables]).loc[b.index] for key in NAMES}

    # consistency: the saved TwoPartEngine gives the same V7 decisions as the bundle on standard cases
    eng = pr.engine_v2.score_table(tables["std"][0])
    ref = "V9" if getattr(pr.engine_v2.s, "claim_gate", False) else "V7"
    assert (eng["decision"].to_numpy() == dec_store[("std", ref)]["decision"].to_numpy()).all()

    for (cat, sub), g in b.groupby(["category", "subcategory"]):
        for key, name in NAMES.items():
            dd = alldec[key].loc[g.index]
            base = {"category": cat, "subcategory": sub, "verifier": name}
            if g["label"].isin(["reliable", "borderline", "unreliable"]).all():
                ape = (g["cand_y_pred"] - g["actual_yield_t_ha"]).abs().to_numpy() / g["actual_yield_t_ha"].to_numpy()
                res.append({**base, "kind": "prediction (error label)", **pred_metrics(dd["decision"].to_numpy(), dd["risk"].to_numpy(), g["label"].to_numpy(), ape)})
            else:
                res.append({**base, "kind": f"candidate yield ({g['label'].iloc[0]})", **claim_metrics(dd["decision"].to_numpy())})
    R = pd.DataFrame(res)
    R.to_csv(T / "p6_benchmark_results_by_subcategory.csv", index=False)

    # category-level summaries for the headline table (real categories only, never pooled with synthetic)
    def cat_rows(mask_fn, label):
        out = []
        for key, name in NAMES.items():
            g = b[mask_fn(b)]
            dd = alldec[key].loc[g.index]
            if g["label"].isin(["reliable", "borderline", "unreliable"]).all():
                ape = (g["cand_y_pred"] - g["actual_yield_t_ha"]).abs().to_numpy() / g["actual_yield_t_ha"].to_numpy()
                out.append({"group": label, "verifier": name, **pred_metrics(dd["decision"].to_numpy(), dd["risk"].to_numpy(), g["label"].to_numpy(), ape)})
            else:
                out.append({"group": label, "verifier": name, **claim_metrics(dd["decision"].to_numpy())})
        return out
    head = []
    head += cat_rows(lambda x: x.category == "A", "A real predictions (2012-14)")
    head += cat_rows(lambda x: (x.category == "D") & x.subcategory.str.endswith("|pred"), "D predictions in drought/heat seasons")
    head += cat_rows(lambda x: x.subcategory == "G1_local_history", "G1 unseen state, local history available")
    head += cat_rows(lambda x: x.subcategory == "G2_no_local_history", "G2 unseen state, no local history")
    head += cat_rows(lambda x: x.category == "H", "H noisy inputs")
    head += cat_rows(lambda x: x.category == "C", "C unit / entry errors (data_error)")
    head += cat_rows(lambda x: x.category == "J", "J above any national yield on record (data_error)")
    head += cat_rows(lambda x: x.category == "E", "E suspected reporting anomalies")
    head += cat_rows(lambda x: x.category == "R", "R genuine reported yields")
    head += cat_rows(lambda x: x.category == "I", "I genuine but unusual yields")
    head += cat_rows(lambda x: (x.category == "D") & x.subcategory.str.endswith("|reported"), "D genuine yields in drought/heat seasons")
    H = pd.DataFrame(head)
    H.to_csv(T / "p6_benchmark_headline.csv", index=False)

    # conformal interval coverage on A (80% nominal) by subgroup
    a = b[b.category == "A"].copy()
    a["covered"] = (a.actual_yield_t_ha >= a.cand_y_lo) & (a.actual_yield_t_ha <= a.cand_y_hi)
    a["width_pct"] = 100 * (a.cand_y_hi - a.cand_y_lo) / a.cand_y_pred
    a = a.merge(d[["state", "crop", "season", "year", "window", "lag1_log_missing"]], on=["state", "crop", "season", "year"])
    cov = [{"subgroup": "all", "n": len(a), "coverage_pct": 100 * a.covered.mean(), "median_width_pct": a.width_pct.median()}]
    for col in ("crop", "window", "year", "lag1_log_missing"):
        for k, g in a.groupby(col):
            cov.append({"subgroup": f"{col}={k}", "n": len(g), "coverage_pct": 100 * g.covered.mean(), "median_width_pct": g.width_pct.median()})
    g1 = b[b.subcategory.str.startswith("G")].copy()
    for k, g in g1.groupby("subcategory"):
        cv = (g.actual_yield_t_ha >= g.cand_y_lo) & (g.actual_yield_t_ha <= g.cand_y_hi)
        cov.append({"subgroup": k, "n": len(g), "coverage_pct": 100 * cv.mean(), "median_width_pct": float((100 * (g.cand_y_hi - g.cand_y_lo) / g.cand_y_pred).median())})
    pd.DataFrame(cov).to_csv(T / "p6_interval_coverage.csv", index=False)

    # S: v1 synthetic contradictions (software-level rule verification; circular by construction)
    test = d[d.split == "test"]
    sc = build_scenarios(test, d, pr, seed=202, n_per_type=50)["contradictory"]
    X, Cd, _, kinds = sc
    st_rows = []
    tS = pr.agent_table(X.set_index(X.index), cand=Cd)
    for key, name in NAMES.items():
        _, dec = bundle.decide(key, tS)
        for kind in sorted(set(kinds)):
            m = (kinds == kind).to_numpy()
            st_rows.append({"verifier": name, "contradiction_type": kind, **claim_metrics(dec[m])})
        st_rows.append({"verifier": name, "contradiction_type": "ALL (400)", **claim_metrics(dec)})
    pd.DataFrame(st_rows).to_csv(T / "p6_synthetic_stress_tests.csv", index=False)

    # figure: headline comparison on A
    hA = H[H.group.str.startswith("A ")].set_index("verifier")
    fig, ax = plt.subplots(figsize=(10, 4.2))
    cols = ["accept_pct", "review_pct", "flag_pct"]
    hA[cols].plot.barh(stacked=True, ax=ax, color=["#4C8C4A", "#D9A441", "#B5483A"])
    ax.set_xlabel("% of 443 real predictions (2012-14)"); ax.legend(["ACCEPT", "REVIEW", "FLAG"], fontsize=8)
    fig.tight_layout(); fig.savefig(F / "p6_decisions_real_predictions.png", dpi=130); plt.close(fig)

    pd.set_option("display.width", 250)
    show = ["group", "verifier", "n", "AUROC_pct", "accept_pct", "review_pct", "flag_pct", "false_rejection_pct",
            "false_acceptance_pct", "unreliable_among_accepted_pct", "flag_recall_pct", "MAPE_accepted_pct"]
    print(H[H.group.str.startswith(("A ", "G", "D pred", "H"))][show].round(1).to_string(index=False))
    print(H[~H.group.str.startswith(("A ", "G", "D pred", "H"))][["group", "verifier", "n", "flag_pct", "not_accepted_pct", "accept_pct"]].round(1).to_string(index=False))
    print(pd.DataFrame(cov).round(1).head(12).to_string(index=False))


if __name__ == "__main__":
    main()

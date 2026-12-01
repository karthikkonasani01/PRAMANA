"""Phase 7 - robustness, ablation and sensitivity of the final v2.1 engine.

* Ablations of every v2.1 mechanism. Where a mechanism is learned, it is refitted with leave-one-year-out on
  the OOF years (2004-2011) and then applied to the frozen benchmark. Benchmark groups: A (real predictions),
  C (unit/entry errors), R (genuine reported yields), I (genuine but unusual yields).
* Threshold sensitivity (bootstrap p5/p95 from Phase 5), label-definition sensitivity, regularisation.
* Graded input noise (0.5x-3x the data-derived scales of benchmark category H).
* Leave-one-state-out per state (benchmark G1/G2) and per-year stability on OOF years.
Outputs: reports/tables/p7_*.csv, reports/figures/p7_*.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pramana import config as C  # noqa: E402
from pramana.engine.v2 import EvidenceRiskModel  # noqa: E402
from pramana.evaluation.benchmark_eval import claim_metrics, load_benchmark, pred_metrics, table_for  # noqa: E402
from pramana.evaluation.verifiers import AGENT_LIST, sufficient_evidence, vetoes  # noqa: E402
from pramana.pipeline import Pramana  # noqa: E402

T, F = C.REPORTS / "tables", C.REPORTS / "figures"
GROUPS = {"A": "real predictions", "C": "unit/entry errors", "R": "genuine reported yields", "I": "genuine unusual yields"}


def decide(t, risk, s, veto_on=True, gate=True, min_evidence=True, active=None, corroboration=False):
    act = active or AGENT_LIST
    veto = vetoes(t, act) if veto_on else np.zeros(len(t), bool)
    suff = sufficient_evidence(t) if min_evidence else np.ones(len(t), bool)
    dec = np.where(veto | (risk >= s["tau_flag"]), "FLAG", np.where((risk <= s["tau_accept"]) & suff, "ACCEPT", "REVIEW"))
    if gate and "historical" in act:
        dec = np.where((dec == "ACCEPT") & t["warn_historical"].fillna(False).astype(bool).to_numpy(), "REVIEW", dec)
    if corroboration:
        nw = sum(t[f"warn_{a}"].fillna(False).astype(bool).to_numpy().astype(int) for a in act)
        dec = np.where((dec == "ACCEPT") & (nw >= 2), "REVIEW", dec)
    return dec


def calibrate_flag(risk, veto, lab, max_frr=0.05):
    for t in np.unique(np.round(np.concatenate([risk, [1.0]]), 4)):
        if np.mean((veto | (risk >= t))[lab == "reliable"]) <= max_frr:
            return float(t)
    return 1.0


def group_metrics(name, b, dec, risk, extra=None):
    out = []
    for g, label in GROUPS.items():
        m = (b["category"] == g).to_numpy()
        gb = b[m]
        if g == "A":
            ape = (gb.cand_y_pred - gb.actual_yield_t_ha).abs().to_numpy() / gb.actual_yield_t_ha.to_numpy()
            met = pred_metrics(dec[m], risk[m], gb.label.to_numpy(), ape)
            out.append({"variant": name, "group": f"{g} {label}", **{k: met[k] for k in ("AUROC_pct", "accept_pct", "review_pct", "flag_pct",
                        "false_rejection_pct", "unreliable_among_accepted_pct", "flag_recall_pct", "MAPE_accepted_pct")}, **(extra or {})})
        else:
            met = claim_metrics(dec[m])
            out.append({"variant": name, "group": f"{g} {label}", **met, **(extra or {})})
    return out


def main():
    d = pd.read_csv(C.INTEGRATED)
    s = yaml.safe_load((C.MODELS_DIR / "engine_v2.yaml").read_text())
    pr = Pramana.load(C.MODELS_DIR / "pramana_v2.joblib")
    o = pd.read_csv(T / "p4_oof_cases.csv.gz")
    lab, y01 = o["label"].to_numpy(), (o["label"] == "unreliable").to_numpy().astype(int)
    fit = lab != "borderline"
    b, rows, cands = load_benchmark(d)
    sub = b.index[b.category.isin(list(GROUPS))]
    b = b.loc[sub].reset_index(drop=True)
    rows, cands = rows.loc[sub].reset_index(drop=True), cands.loc[sub].reset_index(drop=True)
    tb, _ = table_for(pr, rows, cands)
    base_model = pr.engine_v2.risk_model
    res = []

    # ---------------------------------------------------------------- ablations
    def refit_variant(exclude=(), C_=None, labels=None):
        lb = lab if labels is None else labels
        yy = (lb == "unreliable").astype(int)
        ff = lb != "borderline"
        r_oof = np.zeros(len(o))
        for yr in sorted(o.year.unique()):
            tr = (o.year != yr).to_numpy() & ff
            m = EvidenceRiskModel(C=C_ or s["risk_model_C"], exclude=tuple(exclude)).fit(o[tr], yy[tr])
            r_oof[(o.year == yr).to_numpy()] = m.predict_risk(o[o.year == yr])
        full = EvidenceRiskModel(C=C_ or s["risk_model_C"], exclude=tuple(exclude)).fit(o[ff], yy[ff])
        veto = vetoes(o)
        ss = dict(s)
        ss["tau_flag"] = calibrate_flag(r_oof, veto, lb)
        ss["tau_accept"] = min(float(yy.mean()), ss["tau_flag"])
        return full, r_oof, ss

    r_b = base_model.predict_risk(tb)
    variants = [("v2.1 final", {}), ("without Part A vetoes", {"veto_on": False}), ("without claim gate (= v2.0)", {"gate": False}),
                ("without minimum-evidence rule", {"min_evidence": False}), ("with corroboration rule", {"corroboration": True})]
    for name, kw in variants:
        res += group_metrics(name, b, decide(tb, r_b, s, **kw), r_b,
                             {"oof_auroc_pct": np.nan})
    for name, excl in [("risk model without uncertainty inputs", ("log_rel_width", "ood")),
                       ("risk model without soil inputs", ("soil_ph", "soil_oc_pct", "soil_clay_pct")),
                       ("risk model without weather inputs", ("rain_dep_pct", "t2m", "tmax", "tmin_winter", "rh", "srad", "gwr")),
                       ("risk model without history inputs", ("dev_mean3", "dev_lag1", "sd_log", "n_prev", "lag1_log_missing", "district_log_missing"))]:
        m, r_oof, ss = refit_variant(excl)
        rb = m.predict_risk(tb)
        res += group_metrics(name, b, decide(tb, rb, ss), rb,
                             {"oof_auroc_pct": 100 * roc_auc_score(y01[fit], r_oof[fit]), "tau_flag": ss["tau_flag"], "tau_accept": ss["tau_accept"]})
    for agent in AGENT_LIST:
        act = [a for a in AGENT_LIST if a != agent]
        tt, _ = table_for(pr, rows, cands, inactive=[agent])
        rb = base_model.predict_risk(tt)
        res += group_metrics(f"without {agent} agent", b, decide(tt, rb, s, active=act), rb)
    pr.reconcile = False
    tt, _ = table_for(pr, rows, cands)
    pr.reconcile = True
    rb = base_model.predict_risk(tt)
    res += group_metrics("without weather-history reconciliation", b, decide(tt, rb, s), rb)
    pd.DataFrame(res).to_csv(T / "p7_ablation.csv", index=False)

    # ---------------------------------------------------------------- sensitivity
    sens = []
    bs = s["threshold_bootstrap_p5_p95"]
    for tf in bs["tau_flag"] + [s["tau_flag"]]:
        for ta in bs["tau_accept"] + [s["tau_accept"]]:
            ss = dict(s, tau_flag=tf, tau_accept=ta)
            sens += group_metrics(f"tau_flag={tf:.3f}, tau_accept={ta:.3f}", b, decide(tb, r_b, ss), r_b, {"kind": "thresholds"})
    for (lo_, hi_) in [(0.10, 0.20), (0.15, 0.30), (0.20, 0.40)]:
        lbl = np.where(o.ape <= lo_, "reliable", np.where(o.ape > hi_, "unreliable", "borderline"))
        m, r_oof, ss = refit_variant(labels=lbl)
        rb = m.predict_risk(tb)
        ape_b = (b.cand_y_pred - b.actual_yield_t_ha).abs() / b.actual_yield_t_ha
        bb = b.copy()
        A = bb.category == "A"
        bb.loc[A, "label"] = np.where(ape_b[A] <= lo_, "reliable", np.where(ape_b[A] > hi_, "unreliable", "borderline"))
        sens += group_metrics(f"labels reliable<={int(lo_*100)}%, unreliable>{int(hi_*100)}%", bb, decide(tb, rb, ss), rb,
                              {"kind": "label definition", "tau_flag": ss["tau_flag"], "tau_accept": ss["tau_accept"]})
    for c_ in (0.01, 0.1, 1.0, 10.0):
        m, r_oof, ss = refit_variant(C_=c_)
        rb = m.predict_risk(tb)
        sens += group_metrics(f"risk model C={c_}", b, decide(tb, rb, ss), rb,
                              {"kind": "regularisation", "oof_auroc_pct": 100 * roc_auc_score(y01[fit], r_oof[fit])})
    pd.DataFrame(sens).to_csv(T / "p7_sensitivity.csv", index=False)

    # ---------------------------------------------------------------- graded noise
    info = json.loads((C.ROOT / "data" / "benchmark" / "FROZEN.json").read_text())
    rng = np.random.default_rng(77)
    te = d[d.split == "test"].copy()
    noise = []
    for lvl in (0.0, 0.5, 1.0, 2.0, 3.0):
        x = te.copy()
        x["rain_season_mm"] = x["rain_season_mm"] * np.exp(rng.normal(0, lvl * info["rain_noise_sd_log"], len(x)))
        x["rain_dep_pct"] = 100 * (x["rain_season_mm"] / x["rain_normal_mm"] - 1)
        x["soil_ph"] = x["soil_ph"] + rng.normal(0, lvl * info["soil_ph_noise_sd"], len(x))
        for c in ("t2m", "tmax"):
            x[c] = x[c] + rng.normal(0, lvl * 0.5, len(x))      # +-0.5 C per unit level (assumed scale, see report)
        cand = pr.candidates(x)
        t = pr.agent_table(x, cand=cand)
        sc = pr.engine_v2.score_table(t)
        ape = (cand.y_pred - x.yield_t_ha).abs() / x.yield_t_ha
        lbl = np.where(ape <= 0.15, "reliable", np.where(ape > 0.30, "unreliable", "borderline"))
        met = pred_metrics(sc.decision.to_numpy(), sc.risk.to_numpy(), lbl, ape.to_numpy())
        noise.append({"noise_level": lvl, **met})
    nz = pd.DataFrame(noise)
    nz.to_csv(T / "p7_noise_levels.csv", index=False)

    # ---------------------------------------------------------------- LOSO per state + per-year stability
    bfull, _, _ = load_benchmark(d)
    g = bfull[bfull.category.isin(["A", "G"])].copy()
    g["ape"] = (g.cand_y_pred - g.actual_yield_t_ha).abs() / g.actual_yield_t_ha
    per_state = g.pivot_table(index="state", columns="subcategory", values="ape", aggfunc="mean").mul(100)
    per_state["n_test_records"] = g[g.category == "A"].groupby("state").size()
    per_state.round(1).sort_values("n_test_records", ascending=False).to_csv(T / "p7_loso_mape_by_state.csv")
    yr = []
    r_oof = np.zeros(len(o))
    for y_ in sorted(o.year.unique()):
        tr = (o.year != y_).to_numpy() & fit
        m = EvidenceRiskModel(C=s["risk_model_C"]).fit(o[tr], y01[tr])
        r_oof[(o.year == y_).to_numpy()] = m.predict_risk(o[o.year == y_])
    dec = decide(o, r_oof, s)
    for y_, gg in o.assign(dec=dec, r=r_oof).groupby("year"):
        ape = gg.ape.to_numpy()
        yr.append({"year": y_, **pred_metrics(gg.dec.to_numpy(), gg.r.to_numpy(), gg.label.to_numpy(), ape)})
    pd.DataFrame(yr).to_csv(T / "p7_oof_by_year.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(nz.noise_level, nz.accept_pct, marker="o", label="accepted %")
    ax.plot(nz.noise_level, nz.MAPE_accepted_pct, marker="o", label="MAPE of accepted %")
    ax.plot(nz.noise_level, nz.MAPE_all_pct, marker="o", label="MAPE of all %")
    ax.plot(nz.noise_level, nz.unreliable_among_accepted_pct, marker="o", label="unreliable among accepted %")
    ax.set_xlabel("noise level (x data-derived scale)"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(F / "p7_noise_levels.png", dpi=130); plt.close(fig)

    pd.set_option("display.width", 250)
    A = pd.DataFrame(res)
    print(A[A.group.str.startswith("A")][["variant", "AUROC_pct", "accept_pct", "review_pct", "flag_pct", "false_rejection_pct", "unreliable_among_accepted_pct", "flag_recall_pct", "oof_auroc_pct"]].round(1).to_string(index=False))
    print(A[A.group.str.startswith("C")][["variant", "flag_pct", "accept_pct"]].round(1).to_string(index=False))
    print(A[A.group.str.startswith("R")][["variant", "flag_pct", "accept_pct"]].round(1).to_string(index=False))
    S = pd.DataFrame(sens)
    print(S[S.group.str.startswith("A")][["variant", "AUROC_pct", "accept_pct", "false_rejection_pct", "unreliable_among_accepted_pct", "flag_recall_pct"]].round(1).to_string(index=False))
    print(nz[["noise_level", "accept_pct", "MAPE_all_pct", "MAPE_accepted_pct", "unreliable_among_accepted_pct", "false_rejection_pct"]].round(1).to_string(index=False))
    print(pd.DataFrame(yr)[["year", "accept_pct", "false_rejection_pct", "unreliable_among_accepted_pct", "AUROC_pct"]].round(1).to_string(index=False))


if __name__ == "__main__":
    main()

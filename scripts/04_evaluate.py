"""Stage 6 - evaluate PRAMANA (slides 11-12).

1. Scenarios on validation (2010-11) and test (2012-14): normal, noisy, contradictory
2. Thresholds calibrated on VALIDATION only; everything reported on TEST
3. PRAMANA vs. single-signal verifiers (uncertainty / anomaly detection / history / rules)
4. Ablation: PRAMANA without each agent, without penalty, vetoes, corroboration
5. Prediction quality: Baseline vs. Enhanced vs. Enhanced + PRAMANA (accepted predictions)
6. Selective prediction: error of the most-trusted predictions (risk-coverage)
7. Sensitivity of the decisions to weights, penalty strengths and thresholds
8. Robustness to increasing input noise
9. Audit of real reporting errors in the government statistics
10. Worked examples with explanations

Run:  python scripts/04_evaluate.py      (after 02 and 03)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows consoles default to cp1252

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from pramana import config as C  # noqa: E402
from pramana.engine import AGENTS  # noqa: E402
from pramana.evaluation import plotstyle as ps  # noqa: E402
from pramana.evaluation.experiments import IForestBaseline, compare_fairly, evaluate_methods, scenario_table  # noqa: E402
from pramana.evaluation.metrics import (aurc, calibrate_thresholds, decide_by_threshold, decision_metrics,  # noqa: E402
                                        prediction_metrics, risk_coverage)
from pramana.evaluation.scenarios import make_noisy  # noqa: E402
from pramana.pipeline import Pramana  # noqa: E402

N_VAL, N_TEST = 40, 50          # contradictory cases per type
SEED_VAL, SEED_TEST = 101, 202


def main():
    ps.apply()
    import matplotlib.pyplot as plt

    df = pd.read_csv(C.INTEGRATED)
    val_df, test_df = df[df.split == "validation"], df[df.split == "test"]
    pr = Pramana.load(C.MODELS_DIR / "pramana_enhanced.joblib")
    pr_base = Pramana.load(C.MODELS_DIR / "pramana_baseline.joblib")
    cal_cfg = C.engine_config()["calibration"]

    # ------------------------------------------------------------------ 1. scenario tables
    T_val = scenario_table(pr, val_df, df, SEED_VAL, N_VAL)
    T_test = scenario_table(pr, test_df, df, SEED_TEST, N_TEST)
    T_val.to_csv(C.TABLES / "stage6_validation_cases.csv", index=False)
    counts = pd.crosstab(T_test.scenario, T_test.label)
    counts.to_csv(C.TABLES / "stage6_test_case_counts.csv")

    # ------------------------------------------------------------------ 2+3+4. calibrate & compare
    iforest = IForestBaseline().fit(df[df.split == "train"])
    # ablation of the district evidence: same cases, Historical agent without its district check
    pr.agents["historical"].use_district = False
    T_val_nd = scenario_table(pr, val_df, df, SEED_VAL, N_VAL)
    T_test_nd = scenario_table(pr, test_df, df, SEED_TEST, N_TEST)
    pr.agents["historical"].use_district = True
    for a, b in ((T_val, T_val_nd), (T_test, T_test_nd)):
        assert (a[["crop", "state", "season", "year", "scenario", "kind", "label"]].values
                == b[["crop", "state", "season", "year", "scenario", "kind", "label"]].values).all()
    res, outs = evaluate_methods(T_val, T_test, pr, iforest, cal_cfg,
                                 extra={"without district evidence": (T_val_nd, T_test_nd)})
    res.to_csv(C.TABLES / "stage6_methods_comparison.csv", index=False)
    full = res[res.method == "PRAMANA (full)"].iloc[0]
    ta, tf = float(full.accept_threshold), float(full.flag_threshold)
    pr.engine.s.accept_threshold, pr.engine.s.flag_threshold = ta, tf
    pr.save(C.MODELS_DIR / "pramana.joblib")                       # calibrated model used by the API
    yaml.safe_dump({"accept_threshold": ta, "flag_threshold": tf, "weights": pr.engine.s.weights,
                    "calibrated_on": "validation years 2010-2011 (normal + noisy + contradictory scenarios)"},
                   open(C.MODELS_DIR / "engine_calibrated.yaml", "w"), sort_keys=False)

    T_test["decision"] = outs["decisions"]["PRAMANA (full)"]
    T_test["acs"] = outs["test"]["PRAMANA (full)"]["score"]
    T_test.to_csv(C.TABLES / "stage6_test_cases.csv", index=False)

    # fair comparison: same false-rejection budget, same acceptance coverage (both fixed on validation)
    mv = outs["val"]["PRAMANA (full)"]
    d_val = decide_by_threshold(mv["score"], mv["veto"], mv["nwarn"], ta, tf, mv["corroboration"])
    coverage = float(np.mean(d_val[(T_val.scenario == "normal").to_numpy()] == "ACCEPT"))
    fair, per_type = compare_fairly(T_val, T_test, outs, cal_cfg["max_false_rejection"], coverage)
    fair.to_csv(C.TABLES / "stage6_methods_fair_comparison.csv", index=False)
    per_type.to_csv(C.TABLES / "stage6_contradiction_recall_by_method.csv", index=False)

    per_scn = []
    for sc in ["normal", "noisy", "contradictory"]:
        m = T_test.scenario == sc
        per_scn.append({"scenario": sc, **decision_metrics(T_test.decision[m], T_test.label[m], T_test.acs[m])})
    per_scn.append({"scenario": "all (pooled)", **decision_metrics(T_test.decision, T_test.label, T_test.acs)})
    per_scn = pd.DataFrame(per_scn)
    per_scn.to_csv(C.TABLES / "stage6_pramana_by_scenario.csv", index=False)

    # the same, on real cases whose official record passes the district checks (trustworthy labels)
    trusted = []
    for sc in ["normal", "noisy"]:
        for subset, mk in (("all records", np.ones(len(T_test), bool)), ("trustworthy records", T_test.record_trusted.to_numpy(bool)),
                           ("questionable records", ~T_test.record_trusted.to_numpy(bool))):
            m = (T_test.scenario == sc).to_numpy() & mk
            dm = decision_metrics(T_test.decision[m], T_test.label[m], T_test.acs[m])
            acc = m & (T_test.decision == "ACCEPT").to_numpy()
            trusted.append({"scenario": sc, "records": subset, **dm,
                            "MAPE_all_pct": 100 * T_test.ape[m].mean(), "MAPE_accepted_pct": 100 * T_test.ape[acc].mean()})
    trusted = pd.DataFrame(trusted)
    trusted.to_csv(C.TABLES / "stage6_trusted_records.csv", index=False)

    contra = T_test[T_test.scenario == "contradictory"]
    by_kind = (contra.groupby("kind").agg(cases=("decision", "size"),
                                          flagged_pct=("decision", lambda s: 100 * np.mean(s == "FLAG")),
                                          detected_pct=("decision", lambda s: 100 * np.mean(s != "ACCEPT")),
                                          vetoed_pct=("n_critical", lambda s: 100 * np.mean(s > 0)))
               .reset_index().sort_values("flagged_pct", ascending=False))
    by_kind.to_csv(C.TABLES / "stage6_contradiction_types.csv", index=False)

    # ------------------------------------------------------------------ 5. prediction quality
    normal = T_test[T_test.scenario == "normal"]
    base_cand = pr_base.candidates(test_df.reset_index(drop=True))
    base_table = pr_base.agent_table(test_df.reset_index(drop=True), base_cand)
    base_val_table = pr_base.agent_table(val_df.reset_index(drop=True))
    bv_score = pr_base.engine.score_table(base_val_table)
    bv_ape = np.abs(base_val_table.y_pred.to_numpy() - val_df.yield_t_ha.to_numpy()) / val_df.yield_t_ha.to_numpy()
    from pramana.evaluation.scenarios import label_from_ape
    b_ta, b_tf = calibrate_thresholds(bv_score.acs, label_from_ape(bv_ape), bv_score.veto, bv_score.n_warning_agents, True,
                                      cal_cfg["max_false_rejection"], cal_cfg["max_unreliable_share_in_accept"])
    bt = pr_base.engine.score_table(base_table)
    b_dec = decide_by_threshold(bt.acs, bt.veto, bt.n_warning_agents, b_ta, b_tf, True)
    yt = test_df.yield_t_ha.to_numpy()
    pq = [
        {"system": "Baseline model (base-paper inputs)", **prediction_metrics(yt, base_table.y_pred)},
        {"system": "Baseline model + PRAMANA, ACCEPTED only", **prediction_metrics(yt[b_dec == "ACCEPT"], base_table.y_pred[b_dec == "ACCEPT"])},
        {"system": "Enhanced model (PRAMANA inputs)", **prediction_metrics(normal.yield_true, normal.y_pred)},
        {"system": "Enhanced model + PRAMANA, ACCEPTED only", **prediction_metrics(normal.yield_true[normal.decision == "ACCEPT"], normal.y_pred[normal.decision == "ACCEPT"])},
        {"system": "Enhanced model + PRAMANA, ACCEPTED or REVIEW", **prediction_metrics(normal.yield_true[normal.decision != "FLAG"], normal.y_pred[normal.decision != "FLAG"])},
        {"system": "Enhanced model + PRAMANA, FLAGGED only", **prediction_metrics(normal.yield_true[normal.decision == "FLAG"], normal.y_pred[normal.decision == "FLAG"])},
    ]
    pq = pd.DataFrame(pq)
    pq["coverage_pct"] = [100, 100 * np.mean(b_dec == "ACCEPT"), 100, 100 * np.mean(normal.decision == "ACCEPT"),
                          100 * np.mean(normal.decision != "FLAG"), 100 * np.mean(normal.decision == "FLAG")]
    pq.to_csv(C.TABLES / "stage6_prediction_quality.csv", index=False)

    # ------------------------------------------------------------------ 6. risk-coverage (normal test cases)
    mt = outs["test"]
    nmask = (T_test.scenario == "normal").to_numpy()
    rc_methods = {"PRAMANA (full)": "PRAMANA", "Uncertainty only (interval width)": "Uncertainty only",
                  "Conformal interval only (CQR)": "Conformal interval only",
                  "Anomaly detection only (Isolation Forest)": "Anomaly detection only", "Historical range only": "Historical range only"}
    rc_rows, curves = [], {}
    for k, label in rc_methods.items():
        sc = mt[k]["score"][nmask].astype(float)
        if mt[k]["veto"] is not None:
            sc = np.where(mt[k]["veto"][nmask], -1.0, sc)        # vetoed cases are least trusted
        curves[label] = risk_coverage(sc, normal.ape.to_numpy())
        rc_rows.append({"method": label, "AURC_MAPE_pct": aurc(sc, normal.ape.to_numpy()),
                        "MAPE_at_50pct_coverage": float(curves[label].iloc[(curves[label].coverage - 0.5).abs().argmin()].MAPE_pct),
                        "MAPE_at_75pct_coverage": float(curves[label].iloc[(curves[label].coverage - 0.75).abs().argmin()].MAPE_pct)})
    rng = np.random.default_rng(0)
    rand = np.mean([aurc(rng.random(nmask.sum()), normal.ape.to_numpy()) for _ in range(200)])
    rc_rows.append({"method": "Random order (no information)", "AURC_MAPE_pct": rand, "MAPE_at_50pct_coverage": 100 * normal.ape.mean(),
                    "MAPE_at_75pct_coverage": 100 * normal.ape.mean()})
    rc = pd.DataFrame(rc_rows)
    rc.to_csv(C.TABLES / "stage6_risk_coverage.csv", index=False)

    # ------------------------------------------------------------------ 6b. threshold uncertainty (bootstrap of the validation cases)
    thr = threshold_uncertainty(outs, T_val, T_test, cal_cfg)
    thr.to_csv(C.TABLES / "stage6_threshold_uncertainty.csv", index=False)

    # ------------------------------------------------------------------ 7. sensitivity analysis
    sens = sensitivity(pr, T_val, T_test, cal_cfg)
    sens.to_csv(C.TABLES / "stage6_sensitivity.csv", index=False)

    # ------------------------------------------------------------------ 8. noise robustness
    rob = []
    for level in [0.0, 0.5, 1.0, 2.0, 3.0]:
        x = test_df.reset_index(drop=True) if level == 0 else make_noisy(test_df.reset_index(drop=True), np.random.default_rng(7), level)
        t = pr.agent_table(x)
        r = pr.engine.score_table(t)
        ape = np.abs(t.y_pred.to_numpy() - x.yield_t_ha.to_numpy()) / x.yield_t_ha.to_numpy()
        d = r.decision.to_numpy()
        rob.append({"noise_level": level, "accept_pct": 100 * np.mean(d == "ACCEPT"), "review_pct": 100 * np.mean(d == "REVIEW"),
                    "flag_pct": 100 * np.mean(d == "FLAG"), "MAPE_all_pct": 100 * ape.mean(),
                    "MAPE_accepted_pct": 100 * ape[d == "ACCEPT"].mean() if np.any(d == "ACCEPT") else np.nan})
    rob = pd.DataFrame(rob)
    rob.to_csv(C.TABLES / "stage6_noise_robustness.csv", index=False)

    # ------------------------------------------------------------------ 9. audit of real reporting errors
    audit = audit_real_records(pr)
    audit.to_csv(C.TABLES / "stage6_real_record_audit.csv", index=False)

    # ------------------------------------------------------------------ 10. worked examples
    examples = worked_examples(pr, T_test, test_df)
    json.dump(examples, open(C.TABLES / "stage6_worked_examples.json", "w"), indent=2)

    # ------------------------------------------------------------------ 11. reconciliation strength (validation years only)
    sweep = reconciliation_sweep(df, val_df)
    sweep.to_csv(C.TABLES / "stage6_reconciliation_sweep_validation.csv", index=False)

    figures(plt, T_test, per_scn, by_kind, fair, curves, sens, rob, pq, coverage)
    write_results(fair, per_type, per_scn, by_kind, pq, rc, sens, rob, audit, examples, counts, ta, tf, pr, coverage, thr, sweep, trusted)
    print(per_scn.round(1).to_string(index=False))
    print(fair.round(1).to_string(index=False))
    print(per_type.pivot(index="contradiction", columns="method", values="flagged_pct").round(0).to_string())
    print(pq.round(2).to_string(index=False))
    print(rc.round(2).to_string(index=False))


# ====================================================================== helpers
def reconciliation_sweep(df, val_df) -> pd.DataFrame:
    """How much of the model's weather effect should the Historical agent accept? Measured on the
    validation years only (the shipped model uses the full effect, as designed)."""
    pr = Pramana.load(C.MODELS_DIR / "pramana_enhanced.joblib")
    rows = []
    for k in [0.0, 0.5, 1.0]:
        pr.reconcile_strength = k
        T = scenario_table(pr, val_df, df, SEED_VAL, N_VAL)
        r = pr.engine.score_table(T)
        s, lab, v = r.acs.to_numpy(), T.label.to_numpy(), r.veto.to_numpy()
        real = T.scenario.isin(["normal", "noisy"]).to_numpy()
        rel, best = lab == "reliable", -np.inf
        for t in np.unique(np.quantile(s, np.linspace(0, 1, 801))):
            if np.mean((v | (s < t))[rel]) <= 0.05:
                best = t
        flag = v | (s < best)
        rows.append({"strength": k, "auroc_real_pct": decision_metrics(r.decision[real], lab[real], s[real])["auroc_pct"],
                     "real_unreliable_flagged_pct_at_5pct_FR": 100 * flag[real & (lab == "unreliable")].mean(),
                     "contradictions_flagged_pct": 100 * flag[T.scenario.eq("contradictory").to_numpy()].mean(),
                     "historical_warnings_on_reliable_pct": 100 * T.warn_historical[rel & real].mean()})
    return pd.DataFrame(rows)


def threshold_uncertainty(outs, T_val, T_test, cal_cfg, n_boot: int = 200) -> pd.DataFrame:
    """Re-calibrate the thresholds on bootstrap resamples of the validation cases and apply each
    pair to the test cases: how much do the headline numbers depend on the exact thresholds?"""
    mv, mt = outs["val"]["PRAMANA (full)"], outs["test"]["PRAMANA (full)"]
    lab_v, lab_t = T_val.label.to_numpy(), T_test.label.to_numpy()
    sv, vv, nv = (np.asarray(mv[k]) for k in ("score", "veto", "nwarn"))
    nm, cm = (T_test.scenario == "normal").to_numpy(), (T_test.scenario == "contradictory").to_numpy()
    rng, rows = np.random.default_rng(11), []
    for _ in range(n_boot):
        i = rng.integers(0, len(sv), len(sv))
        ta, tf = calibrate_thresholds(sv[i], lab_v[i], vv[i], nv[i], mv["corroboration"],
                                      cal_cfg["max_false_rejection"], cal_cfg["max_unreliable_share_in_accept"])
        d = decide_by_threshold(mt["score"], mt["veto"], mt["nwarn"], ta, tf, mt["corroboration"])
        acc = d[nm] == "ACCEPT"
        rows.append({"accept_threshold": ta, "flag_threshold": tf, "normal_accept_pct": 100 * acc.mean(),
                     "unreliable_in_accepted_pct": 100 * np.mean(lab_t[nm][acc] == "unreliable") if acc.any() else np.nan,
                     "false_rejection_pct": 100 * np.mean(d[nm][lab_t[nm] == "reliable"] == "FLAG"),
                     "contradictions_flagged_pct": 100 * np.mean(d[cm] == "FLAG"),
                     "contradictions_accepted_pct": 100 * np.mean(d[cm] == "ACCEPT")})
    b = pd.DataFrame(rows)
    return pd.DataFrame({"quantity": b.columns, "median": b.median().values, "p5": b.quantile(0.05).values,
                         "p95": b.quantile(0.95).values})


def sensitivity(pr, T_val, T_test, cal_cfg) -> pd.DataFrame:
    """Re-calibrate thresholds on validation for each setting, report test metrics."""
    base = pr.engine.s
    rows = []

    def run(name, group, s, recalibrate=True):
        rv, rt = pr.engine.score_table(T_val, s), pr.engine.score_table(T_test, s)
        if recalibrate:
            ta, tf = calibrate_thresholds(rv.acs, T_val.label, rv.veto, rv.n_warning_agents, s.corroboration_rule,
                                          cal_cfg["max_false_rejection"], cal_cfg["max_unreliable_share_in_accept"])
        else:
            ta, tf = s.accept_threshold, s.flag_threshold
        d = decide_by_threshold(rt.acs, rt.veto, rt.n_warning_agents, ta, tf, s.corroboration_rule)
        m = decision_metrics(d, T_test.label, rt.acs)
        nm = (T_test.scenario == "normal").to_numpy()
        mn = decision_metrics(d[nm], T_test.label.to_numpy()[nm], rt.acs.to_numpy()[nm])
        rows.append({"setting": name, "group": group, **{f"w_{a}": s.weights.get(a, 0) for a in AGENTS},
                     "accept_threshold": ta, "flag_threshold": tf, "flag_f1_pct": m["flag_f1_pct"],
                     "false_acceptance_pct": m["false_acceptance_pct"], "false_rejection_pct": m["false_rejection_pct"],
                     "auroc_pct": m["auroc_pct"], "normal_auroc_pct": mn["auroc_pct"],
                     "normal_unreliable_in_accepted_pct": mn["unreliable_in_accepted_pct"]})

    run("default weights", "default", base)
    for a in AGENTS:
        for f in (0.5, 1.5):
            w = dict(base.weights); w[a] *= f
            run(f"{a} weight x{f}", "one weight changed", base.copy(weights=w))
    run("equal weights", "weights", base.copy(weights={a: 0.25 for a in AGENTS}))
    rng = np.random.default_rng(11)
    for i in range(150):
        w = rng.dirichlet(np.ones(len(AGENTS)))
        run(f"random weights #{i}", "random weights (Dirichlet)", base.copy(weights=dict(zip(AGENTS, w))))
    for f in (0.0, 0.5, 2.0):
        run(f"uncertainty penalty x{f}", "penalty strength",
            base.copy(lambda_model=base.lambda_model * f, lambda_ood=base.lambda_ood * f, lambda_coverage=base.lambda_coverage * f))
    for d in (-0.05, 0.05):
        run(f"both thresholds {d:+.2f}", "thresholds (not re-calibrated)",
            base.copy(accept_threshold=base.accept_threshold + d, flag_threshold=base.flag_threshold + d), recalibrate=False)
    return pd.DataFrame(rows)


def audit_real_records(pr) -> pd.DataFrame:
    """Verify REPORTED yields of records set aside as implausible, plus the full test set,
    treating each reported value as the 'candidate'. This shows PRAMANA auditing statistics."""
    bad = pd.read_csv(C.REAL_ANOMALIES)
    rows = []
    for _, r in bad.iterrows():
        inp = {"crop": r.crop, "state": r.state, "season": r.season, "year": int(r.year), "candidate_yield": float(r.yield_t_ha)}
        out = pr.verify_case(inp)
        rows.append({"state": r.state, "crop": r.crop, "season": r.season, "year": int(r.year), "reported_yield_t_ha": r.yield_t_ha,
                     "area_ha": r.area_ha, "set_aside_because": r.reason, "pramana_decision": out["decision"],
                     "acs": out["agronomic_consistency_score"], "main_reason": (out["vetoes"] or out["reasons"] or [""])[0]})
    return pd.DataFrame(rows)


def worked_examples(pr, T_test, test_df) -> list:
    """One ACCEPT, one REVIEW, one FLAG from normal test cases + two contradictions."""
    ex = []
    nt = T_test[T_test.scenario == "normal"].reset_index(drop=True)
    pick = []
    for dec in ["ACCEPT", "REVIEW", "FLAG"]:
        c = nt[nt.decision == dec]
        if len(c):
            pick.append(c.sort_values("ape").iloc[len(c) // 2] if dec == "ACCEPT" else c.sort_values("ape").iloc[-1])
    for r in pick:
        out = pr.verify_case({"crop": r.crop, "state": r.state, "season": r.season, "year": int(r.year)})
        ex.append({"title": f"{r.crop}, {r.state}, {r.season} {int(r.year)}", "actual_yield_t_ha": round(float(r.yield_true), 3),
                   "predicted_t_ha": out["candidate_yield_t_ha"], "decision": out["decision"],
                   "acs": out["agronomic_consistency_score"], "explanation": out["explanation"], "reasons": out["reasons"]})
    r = nt.iloc[0]
    out = pr.verify_case({"crop": r.crop, "state": r.state, "season": r.season, "year": int(r.year),
                          "candidate_yield": float(r.y_pred) * 10})
    ex.append({"title": f"Unit error: {r.crop}, {r.state} {int(r.year)} reported x10", "predicted_t_ha": out["candidate_yield_t_ha"],
               "decision": out["decision"], "acs": out["agronomic_consistency_score"], "explanation": out["explanation"],
               "reasons": out["vetoes"] + out["reasons"]})
    out = pr.verify_case({"crop": "Wheat", "state": "Punjab", "season": "Kharif", "year": 2013})
    ex.append({"title": "Season contradiction: Wheat declared in Kharif, Punjab 2013", "predicted_t_ha": out["candidate_yield_t_ha"],
               "decision": out["decision"], "acs": out["agronomic_consistency_score"], "explanation": out["explanation"],
               "reasons": out["vetoes"] + out["reasons"]})
    return ex


def figures(plt, T_test, per_scn, by_kind, fair, curves, sens, rob, pq, coverage):
    # decisions by scenario (stacked, status colours + labels)
    fig, ax = plt.subplots(figsize=(8.6, 2.9))
    scen = ["normal", "noisy", "contradictory"]
    left = np.zeros(len(scen))
    for dec in ["ACCEPT", "REVIEW", "FLAG"]:
        vals = np.array([100 * np.mean(T_test[T_test.scenario == s].decision == dec) for s in scen])
        ax.barh(scen, vals, left=left, height=0.5, color=ps.STATUS[dec], edgecolor="white", linewidth=2, label=dec)
        for i, v in enumerate(vals):
            if v >= 7:
                ax.text(left[i] + v / 2, i, f"{v:.0f}%", ha="center", va="center", fontsize=9,
                        color="#0b0b0b" if dec == "REVIEW" else "white")
        left += vals
    ax.invert_yaxis(); ax.set_xlim(0, 100); ax.grid(False)
    ax.set_xlabel("Share of test cases (2012-2014)")
    ax.set_title("PRAMANA decisions by scenario")
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.12))
    fig.tight_layout(); fig.savefig(C.FIGURES / "stage6_decisions_by_scenario.png"); plt.close(fig)

    # contradiction types
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    k = by_kind.sort_values("flagged_pct", ascending=True)
    names = [s.replace("_", " ") for s in k["kind"]]
    ax.barh(names, k["flagged_pct"], height=0.45, color=ps.BLUE)
    for i, (f, d) in enumerate(zip(k["flagged_pct"], k["detected_pct"])):
        ax.text(f + 1, i, f"{f:.0f}% flagged" + (f"  ({d:.0f}% not accepted)" if d > f else ""), va="center", fontsize=8.5, color=ps.INK)
    ax.set_xlim(0, 135); ax.set_xticks(range(0, 101, 20)); ax.spines["bottom"].set_bounds(0, 100)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Contradictory test cases flagged (%)")
    ax.set_title("Detection by type of contradiction")
    fig.tight_layout(); fig.savefig(C.FIGURES / "stage6_contradiction_types.png"); plt.close(fig)

    # methods comparison at equal budgets (emphasis on PRAMANA)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), sharey=True)
    order = fair.sort_values("unreliable_flagged_pct", ascending=False)
    colors = [ps.BLUE if m == "PRAMANA (full)" else ps.MUTED for m in order.method]
    ps.hbar(axes[0], list(order.method), list(order.unreliable_flagged_pct), colors, fmt="{:.0f}%",
            xlabel="Unreliable test cases flagged (%)", title="Detection\n(same 5% false-rejection budget)")
    ps.hbar(axes[1], list(order.method), list(order.accepted_unreliable_pct), colors, fmt="{:.0f}%",
            xlabel="Unreliable among accepted real cases (%) - lower is better",
            title=f"Acceptance\n(same {100*coverage:.0f}% of real cases accepted)")
    axes[1].tick_params(axis="y", labelleft=False)
    fig.tight_layout(); fig.savefig(C.FIGURES / "stage6_methods_comparison.png"); plt.close(fig)

    # risk-coverage
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    cols = {"PRAMANA": ps.BLUE, "Uncertainty only": ps.ORANGE, "Anomaly detection only": ps.AQUA, "Historical range only": ps.SERIES[3],
            "Conformal interval only": ps.SERIES[4]}
    for name, cdf in curves.items():
        ax.plot(100 * cdf.coverage, cdf.MAPE_pct, color=cols[name], label=name)
        ax.plot(100 * cdf.coverage.iloc[-1], cdf.MAPE_pct.iloc[-1], "o", color=cols[name], markersize=5, markeredgecolor="white")
    ax.set_xlabel("Share of predictions kept, most trusted first (%)")
    ax.set_ylabel("Mean absolute % error of kept predictions")
    ax.set_title("Selective prediction on real test cases (2012-2014)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    fig.tight_layout(); fig.savefig(C.FIGURES / "stage6_risk_coverage.png"); plt.close(fig)

    # sensitivity (random weights)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3))
    rw = sens[sens.group == "random weights (Dirichlet)"]
    d0 = sens[sens.group == "default"].iloc[0]
    for ax, col, title in [(axes[0], "flag_f1_pct", "FLAG F1, all scenarios (%)"),
                           (axes[1], "normal_unreliable_in_accepted_pct", "Unreliable among accepted real cases (%)"),
                           (axes[2], "normal_auroc_pct", "AUROC on real cases (%)")]:
        ax.hist(rw[col].dropna(), bins=18, color=ps.MUTED, edgecolor="white", linewidth=1)
        ax.axvline(d0[col], color=ps.BLUE, linewidth=2)
        ax.text(d0[col], ax.get_ylim()[1] * 0.92, "default ", color=ps.INK, fontsize=8.5, ha="right")
        ax.set_title(title, fontsize=10.5); ax.grid(axis="x", visible=False)
    fig.suptitle("Sensitivity: 150 random agent-weight vectors (thresholds re-calibrated each time)", x=0.01, ha="left",
                 fontsize=11.5, fontweight="bold")
    fig.tight_layout(); fig.savefig(C.FIGURES / "stage6_sensitivity.png"); plt.close(fig)

    # noise robustness
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for col, dec in [("accept_pct", "ACCEPT"), ("review_pct", "REVIEW"), ("flag_pct", "FLAG")]:
        axes[0].plot(rob.noise_level, rob[col], marker="o", color=ps.STATUS[dec], label=dec, markersize=5, markeredgecolor="white")
    axes[0].set_xlabel("Input noise level (1 = typical measurement noise)"); axes[0].set_ylabel("Share of test cases (%)")
    axes[0].set_title("Decisions as inputs get noisier"); axes[0].legend()
    axes[1].plot(rob.noise_level, rob.MAPE_all_pct, marker="o", color=ps.MUTED, label="all predictions", markersize=5, markeredgecolor="white")
    axes[1].plot(rob.noise_level, rob.MAPE_accepted_pct, marker="o", color=ps.BLUE, label="ACCEPTED predictions", markersize=5, markeredgecolor="white")
    axes[1].set_xlabel("Input noise level"); axes[1].set_ylabel("Mean absolute % error")
    axes[1].set_title("Error of what PRAMANA accepts"); axes[1].legend()
    fig.tight_layout(); fig.savefig(C.FIGURES / "stage6_noise_robustness.png"); plt.close(fig)

    # prediction quality
    fig, ax = plt.subplots(figsize=(8.2, 3.4))
    sel = pq[pq.system.isin(["Baseline model (base-paper inputs)", "Enhanced model (PRAMANA inputs)",
                             "Enhanced model + PRAMANA, ACCEPTED only", "Enhanced model + PRAMANA, FLAGGED only"])]
    colors = [ps.MUTED, ps.MUTED, ps.BLUE, ps.STATUS["FLAG"]]
    labels = [f"{s} ({c:.0f}% of cases)" if c < 100 else s for s, c in zip(sel.system, sel.coverage_pct)]
    ps.hbar(ax, labels, list(sel.MAPE_pct), colors, fmt="{:.1f}%", xlabel="Mean absolute % error on 2012-2014",
            title="Prediction error: models and PRAMANA decisions")
    fig.tight_layout(); fig.savefig(C.FIGURES / "stage6_prediction_quality.png"); plt.close(fig)


def write_results(fair, per_type, per_scn, by_kind, pq, rc, sens, rob, audit, examples, counts, ta, tf, pr, coverage, thr, sweep, trusted):
    f = lambda v, d=1: "-" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{d}f}"  # noqa: E731
    L = ["# PRAMANA - Results\n", "Auto-generated by `scripts/04_evaluate.py`. Thresholds were calibrated on the validation "
         "years (2010-2011) only; every number below is on the untouched test years (2012-2014).\n"]
    L.append(f"**Calibrated thresholds:** ACCEPT if ACS >= {ta:.3f}; FLAG if ACS < {tf:.3f}; REVIEW in between. "
             f"Agent weights: {', '.join(f'{k} {v}' for k, v in pr.engine.s.weights.items())}.\n")
    L.append("## Test cases\n")
    L.append(counts.to_markdown())
    L.append("\n## 1. Decisions by scenario (PRAMANA, test years)\n")
    L.append("| Scenario | Cases | ACCEPT % | REVIEW % | FLAG % | Unreliable caught (not accepted) % | False acceptance % | "
             "False rejection % | FLAG precision % | FLAG recall % | Unreliable among ACCEPTED % | AUROC % |\n|---|---|---|---|---|---|---|---|---|---|---|---|")
    for _, r in per_scn.iterrows():
        L.append(f"| {r.scenario} | {r.n} | {f(r.accept_pct)} | {f(r.review_pct)} | {f(r.flag_pct)} | {f(r.detected_pct)} | "
                 f"{f(r.false_acceptance_pct)} | {f(r.false_rejection_pct)} | {f(r.flag_precision_pct)} | {f(r.flag_recall_pct)} | "
                 f"{f(r.unreliable_in_accepted_pct)} | {f(r.get('auroc_pct'))} |")
    L.append("\n## 2. Contradiction detection by type\n")
    L.append("| Contradiction | Cases | Flagged % | Not accepted % | Caught by a critical veto % |\n|---|---|---|---|---|")
    for _, r in by_kind.iterrows():
        L.append(f"| {r.kind.replace('_', ' ')} | {r.cases} | {f(r.flagged_pct)} | {f(r.detected_pct)} | {f(r.vetoed_pct)} |")
    L.append("\n## 3. PRAMANA vs. single-signal verifiers and ablations\n")
    L.append("Compared at equal budgets so that no method looks good by refusing to decide: every method may FLAG at most "
             f"5% of reliable validation cases, and every method ACCEPTS the same share ({100*coverage:.0f}%) of real test "
             "cases (its most trusted ones). AUROC is threshold-free.\n")
    L.append("| Method | Unreliable flagged % | Real-case unreliable flagged % | Contradictions flagged % | False rejection (test) % | "
             "FLAG precision % | Unreliable among accepted % | MAPE of accepted % | AUROC all % | AUROC real cases % |\n"
             "|---|---|---|---|---|---|---|---|---|---|")
    for _, r in fair.sort_values("unreliable_flagged_pct", ascending=False).iterrows():
        L.append(f"| {r.method} | {f(r.unreliable_flagged_pct)} | {f(r.real_unreliable_flagged_pct)} | {f(r.contradictions_flagged_pct)} | "
                 f"{f(r.false_rejection_pct)} | {f(r.flag_precision_pct)} | {f(r.accepted_unreliable_pct)} | {f(r.accepted_MAPE_pct)} | "
                 f"{f(r.auroc_all_pct)} | {f(r.auroc_real_cases_pct)} |")
    L.append("\n### Contradictions flagged by each single-signal verifier vs. PRAMANA (%)\n")
    piv = per_type[per_type.method.isin(["PRAMANA (full)", "Uncertainty only (interval width)", "Anomaly detection only (Isolation Forest)",
                                         "Historical range only", "Agronomic rules only (crop requirements)"])]
    piv = piv.pivot(index="contradiction", columns="method", values="flagged_pct")
    piv.index = [i.replace("_", " ") for i in piv.index]
    L.append(piv.round(0).to_markdown())
    L.append("\n### Trustworthy vs. questionable official records\n")
    L.append("Each state record was checked against its own districts (pramana/data/district.py): yields carried forward "
             "unchanged, one factor applied to every district, impossible district figures, missing districts, area jumps, "
             "composition shifts. The ground truth of questionable records is itself doubtful, so results are shown both ways.\n")
    cols = ["scenario", "records", "n", "accept_pct", "flag_pct", "false_rejection_pct", "unreliable_in_accepted_pct",
            "auroc_pct", "MAPE_all_pct", "MAPE_accepted_pct"]
    L.append(trusted[cols].round(1).to_markdown(index=False))
    L.append("\n## 4. Prediction quality (real test cases)\n")
    L.append("| System | Cases kept % | MAE t/ha | RMSE t/ha | R² % | MAPE % | Predictions with error > 30 % |\n|---|---|---|---|---|---|---|")
    for _, r in pq.iterrows():
        L.append(f"| {r.system} | {f(r.coverage_pct)} | {f(r.MAE_t_ha, 3)} | {f(r.RMSE_t_ha, 3)} | {f(r.R2_pct)} | {f(r.MAPE_pct)} | "
                 f"{f(100 * r.share_error_gt_30pct)} % |")
    L.append("\n## 5. Selective prediction (risk-coverage, real test cases)\n")
    L.append("Lower is better. AURC = average error over all coverage levels.\n")
    L.append(rc.to_markdown(index=False, floatfmt=".2f"))
    L.append("\n### Threshold uncertainty\n")
    L.append("The thresholds are re-calibrated on 200 bootstrap resamples of the validation cases and each pair is applied "
             "to the test cases (median and 5-95% range). Detection of contradictions barely depends on the thresholds; "
             "the share of normal predictions accepted does, so it should always be quoted with its threshold.\n")
    L.append(thr.round(3).to_markdown(index=False))
    L.append("\n### Weather-history reconciliation\n")
    L.append("When the Weather agent finds a stressful season, the Historical agent compares the prediction with a trend "
             "shifted by the model's estimate of the weather effect. Validation years only, at a 5% false-rejection budget "
             "(strength 1.0 = full effect, used by the shipped model; 0 = off):\n")
    L.append(sweep.round(1).to_markdown(index=False))
    L.append("\nOn the validation years it changes neither the overall ranking (AUROC) nor the share of reliable predictions "
             "with a historical warning, and it lowers budgeted detection slightly. Its effect is targeted: a correct low "
             "prediction in a drought is no longer held against the model, and a bumper claim in a drought moves further "
             "from what history allows. The ablation row in section 3 shows the same trade-off on the test years.\n")
    L.append("\n## 6. Sensitivity analysis\n")
    g = sens.groupby("group")[["flag_f1_pct", "false_acceptance_pct", "false_rejection_pct", "normal_auroc_pct"]].agg(["mean", "min", "max"])
    g.columns = [f"{a} {b}" for a, b in g.columns]
    L.append(g.round(1).to_markdown())
    L.append("\n## 7. Robustness to input noise (real test cases)\n")
    L.append(rob.to_markdown(index=False, floatfmt=".1f"))
    L.append("\n## 8. Auditing real reporting errors in data.gov.in statistics\n")
    L.append("Each record below was set aside by the plausibility filter; here PRAMANA verifies the *reported* yield.\n")
    L.append(audit.drop(columns=["main_reason"]).to_markdown(index=False, floatfmt=".3f"))
    L.append("\n## 9. Worked examples\n")
    for e in examples:
        L.append(f"**{e['title']}** - decision **{e['decision']}** (ACS {e['acs']:.2f}).  ")
        L.append(f"{e['explanation']}\n")
    (C.REPORTS / "RESULTS.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()

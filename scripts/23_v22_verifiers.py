"""v2.2 Tasks 4, 5 and 7 - risk-model target, verifier comparison and abstention, development years only.

Input: reports/tables/v22/oof_*.csv.gz (scripts/22_v22_oof_tables.py; target years 2004-2017).
Protocol: forward chaining. For each evaluation year Y = 2008..2017 every risk model, threshold and claim limit is
fitted on cases of years 2004..Y-1 only and applied to year Y. Results pool the evaluation years.

Thresholds (deployable engines)
  tau_flag   95th percentile of the risk of reliable (APE <= 15%) training cases       (false rejection <= 5%)
  tau_accept unconditional base rate of APE > 30% in the training cases                (v2.1 base-rate rule)
  z_flag     95th percentile of candidate_z of genuine official yields in training years (genuine claims flagged <= 5%)

Adoption rule for the v2.2 engine, fixed before running (DEVELOPMENT_LOG v2.2): adopt if, on the pooled evaluation
years, (1) false rejection <= 5.5%, (2) genuine claims flagged <= the v2.1-structure engine, (3) entry errors accepted
<= the v2.1-structure engine + 0.5 points, (4) no-history cases FLAGGED < the v2.1-structure engine, and (5) the AUROC
difference to the v2.1-structure engine has a 95% CI lower bound > -1 point. Otherwise keep the v2.1 structure.

Outputs (reports/tables/v22/): risk_calibration.csv, risk_calibration_curve.csv, verifier_scores.csv,
verifier_matched.csv, verifier_risk_coverage.csv, engine_comparison.csv, engine_bootstrap.csv, engine_by_group.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pramana import config as C  # noqa: E402
from pramana.engine.v2 import TwoPartEngine, V2Settings  # noqa: E402
from pramana.engine.v22 import EngineV22, RiskModelV22, V22Settings, candidate_position  # noqa: E402

T = C.REPORTS / "tables" / "v22"
EVAL_YEARS = range(2008, 2018)
FR_TARGET = 0.05


def load(name):
    t = pd.read_csv(T / f"oof_{name}.csv.gz", low_memory=False)
    if "y_model" not in t:
        t["y_model"] = np.sqrt(t["y_lo"] * t["y_hi"])      # exact for the v2.2 normalised interval
    if "interval_calibrated" not in t:
        t["interval_calibrated"] = 1.0
    for c in [c for c in t.columns if c.startswith(("crit_", "warn_"))]:
        t[c] = t[c].astype(str).str.lower().isin(["true", "1", "1.0"])
    return t


class Platt:
    """Conditional model re-calibrated to the unconditional event on later years (logistic on logit(risk))."""
    def __init__(self, base, cal_t, cal_ape):
        self.base = base
        r = np.clip(base.predict_risk(cal_t), 1e-6, 1 - 1e-6)
        self.lr = LogisticRegression(C=1e6).fit(np.log(r / (1 - r))[:, None], (np.asarray(cal_ape) > 0.3).astype(int))

    def predict_risk(self, t):
        r = np.clip(self.base.predict_risk(t), 1e-6, 1 - 1e-6)
        return self.lr.predict_proba(np.log(r / (1 - r))[:, None])[:, 1]


def ece(y, p, bins=10):
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    return float(sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any()))


def main():
    cases, claims, errs, nohist, loso = (load(n) for n in ("cases", "claims", "entry_errors", "nohist", "loso"))
    rows = {k: [] for k in ("pred", "claims", "errs", "nohist", "loso")}
    risk_cols = ["risk_cond", "risk_cond_platt", "risk_all", "risk_3class"]
    for Y in EVAL_YEARS:
        tr = cases[cases.year < Y]
        risk = {"cond": RiskModelV22(target="conditional").fit(tr, tr["ape"]),
                "all": RiskModelV22(target="all").fit(tr, tr["ape"]),
                "3class": RiskModelV22(target="three_class").fit(tr, tr["ape"])}
        inner = tr[tr.year < Y - 2]
        cal = tr[tr.year >= Y - 2]
        risk["cond_platt"] = Platt(RiskModelV22(target="conditional").fit(inner, inner["ape"]), cal, cal["ape"])
        rel = tr["ape"] <= 0.15
        base_rate = float((tr["ape"] > 0.3).mean())
        # deployable engines
        tf_cond = float(np.quantile(risk["cond"].predict_risk(tr[rel]), 1 - FR_TARGET))
        tf_all = float(np.quantile(risk["all"].predict_risk(tr[rel]), 1 - FR_TARGET))
        cl_tr = claims[claims.year < Y]
        z_flag = float(np.quantile(candidate_position(cl_tr), 1 - FR_TARGET))
        v21 = TwoPartEngine(risk["cond"], V2Settings(tau_accept=base_rate, tau_flag=tf_cond, claim_gate=True))
        v22 = EngineV22(risk["all"], V22Settings(tau_accept=base_rate, tau_flag=tf_all, z_flag=z_flag))
        tf_3c = float(np.quantile(risk["3class"].predict_risk(tr[rel]), 1 - FR_TARGET))
        v22b = EngineV22(risk["3class"], V22Settings(tau_accept=base_rate, tau_flag=tf_3c, z_flag=z_flag,
                                                     abstain_rule="no_history", claim_max_risk=True))
        # v2.2c: tau_flag from reliable training cases that are eligible for a risk FLAG (>= 1 earlier record and
        # Historical evidence), because the false-rejection target applies to the cases a risk FLAG can reach
        elig = (tr["in_n_prev"].fillna(0) >= 1) & (tr["c_historical"].fillna(0) >= 0.3)
        tf_3c_elig = float(np.quantile(risk["3class"].predict_risk(tr[rel & elig]), 1 - FR_TARGET))
        v22c = EngineV22(risk["3class"], V22Settings(tau_accept=base_rate, tau_flag=tf_3c_elig, z_flag=z_flag,
                                                     abstain_rule="no_history", claim_max_risk=True))
        v22_noabst = EngineV22(risk["all"], V22Settings(tau_accept=base_rate, tau_flag=tf_all, z_flag=z_flag,
                                                        require_calibrated_interval=False))
        for key, src in (("pred", cases), ("claims", claims), ("errs", errs), ("nohist", nohist), ("loso", loso)):
            te = src[src.year == Y].copy()
            if te.empty:
                continue
            for rk, m in risk.items():
                te[f"risk_{rk.replace('3class', '3class')}"] = m.predict_risk(te)
            te = te.rename(columns={"risk_cond_platt": "risk_cond_platt"})
            te["dec_v21"] = v21.score_table(te)["decision"].to_numpy()
            s22 = v22.score_table(te)
            te["dec_v22"], te["reason_v22"], te["z"] = s22["decision"].to_numpy(), s22["decision_reason"].to_numpy(), s22["candidate_z"].to_numpy()
            te["dec_v22_no_interval_requirement"] = v22_noabst.score_table(te)["decision"].to_numpy()
            s22b = v22b.score_table(te)
            te["dec_v22b"], te["reason_v22b"] = s22b["decision"].to_numpy(), s22b["decision_reason"].to_numpy()
            te["tau_flag_3c"] = tf_3c
            s22c = v22c.score_table(te)
            te["dec_v22c"], te["reason_v22c"], te["tau_flag_3c_elig"] = s22c["decision"].to_numpy(), s22c["decision_reason"].to_numpy(), tf_3c_elig
            # v2.2 without abstention: risk-FLAG allowed when evidence is insufficient (ablation of Task 7 change)
            ab = te["dec_v22"].copy()
            insuff = ~s22["sufficient_evidence"].to_numpy() & ~s22["is_claim"].to_numpy() & ~s22["veto"].to_numpy()
            ab[insuff & (te["risk_all"].to_numpy() >= tf_all)] = "FLAG"
            te["dec_v22_no_abstention"] = ab.to_numpy()
            te["eval_year"], te["tau_flag_all"], te["tau_accept"], te["z_flag"] = Y, tf_all, base_rate, z_flag
            rows[key].append(te)
    R = {k: pd.concat(v, ignore_index=True) for k, v in rows.items()}
    for k, v in R.items():
        v.to_csv(T / f"eval_{k}.csv.gz", index=False)
    P = R["pred"]
    y_all = (P["ape"] > 0.3).astype(int).to_numpy()

    # ---------------------------------------------------------------- Task 4: risk calibration
    cal_rows, curve = [], []
    for rc in risk_cols:
        p = P[rc].to_numpy()
        core = (P["ape"] <= 0.15) | (P["ape"] > 0.30)
        cal_rows.append({"risk_model": rc, "n": len(P), "event_rate": y_all.mean(), "mean_predicted": p.mean(),
                         "brier": brier_score_loss(y_all, p), "log_loss": log_loss(y_all, np.clip(p, 1e-6, 1 - 1e-6)),
                         "ECE_10bins": ece(y_all, p), "AUROC_all_pct": 100 * roc_auc_score(y_all, p),
                         "AUPRC_all_pct": 100 * average_precision_score(y_all, p),
                         "AUROC_reliable_vs_unreliable_pct": 100 * roc_auc_score(y_all[core], p[core])})
        q = pd.qcut(p, 10, labels=False, duplicates="drop")
        for b in sorted(set(q)):
            curve.append({"risk_model": rc, "bin": int(b), "mean_predicted": p[q == b].mean(),
                          "observed_rate": y_all[q == b].mean(), "n": int((q == b).sum())})
    pd.DataFrame(cal_rows).to_csv(T / "risk_calibration.csv", index=False)
    pd.DataFrame(curve).to_csv(T / "risk_calibration_curve.csv", index=False)

    # ---------------------------------------------------------------- Task 5: verifier scores at matched operating points
    veto = np.zeros(len(P), bool)
    for c in [c for c in P.columns if c.startswith("crit_")]:
        veto |= P[c].to_numpy()
    scores = {"Historical only": (1 - P["s_historical"]).fillna(0.5).to_numpy(),
              "Conformal only (interval width)": P["rel_width"].to_numpy(),
              "Rules only (10 x critical + warnings)": (10 * P["n_critical"] + P["n_warning"]).to_numpy(float),
              "Single logistic, conditional target (v2.1 V7)": P["risk_cond"].to_numpy(),
              "Single logistic, all cases (v2.2)": P["risk_all"].to_numpy(),
              "Three-class logistic": P["risk_3class"].to_numpy(),
              "v2.1-structure hybrid (vetoes + conditional risk)": np.where(veto, 1.0, P["risk_cond"]),
              "v2.2 hybrid (vetoes + all-case risk)": np.where(veto, 1.0, P["risk_all"]),
              "v2.2b hybrid (vetoes + three-class risk)": np.where(veto, 1.0, P["risk_3class"])}
    v22_cov = float((P["dec_v22b"] == "ACCEPT").mean())
    rel, unrel = (P["ape"] <= 0.15).to_numpy(), y_all.astype(bool)
    matched, rc_rows, sc_rows = [], [], []
    for name, s in scores.items():
        core = rel | unrel
        sc_rows.append({"verifier": name, "AUROC_reliable_vs_unreliable_pct": 100 * roc_auc_score(unrel[core], s[core]),
                        "AUROC_all_pct": 100 * roc_auc_score(y_all, s), "AUPRC_all_pct": 100 * average_precision_score(y_all, s)})
        tf = np.quantile(s[rel], 1 - FR_TARGET)
        flag = s >= tf if np.mean(s >= tf) < 0.5 else s > tf
        order = np.argsort(s, kind="stable")
        acc = np.zeros(len(s), bool)
        acc[order[: int(round(v22_cov * len(s)))]] = True
        acc &= ~flag
        matched.append(op_metrics(name + " @ matched FR 5% / coverage", flag, acc, P, y_all))
        for cov in np.arange(0.1, 1.01, 0.1):
            a = np.zeros(len(s), bool); a[order[: int(round(cov * len(s)))]] = True
            rc_rows.append({"verifier": name, "coverage": round(cov, 1),
                            "unreliable_among_accepted_pct": 100 * y_all[a].mean(),
                            "MAPE_accepted_pct": 100 * P["ape"][a].mean()})
    pd.DataFrame(sc_rows).to_csv(T / "verifier_scores.csv", index=False)
    pd.DataFrame(matched).to_csv(T / "verifier_matched.csv", index=False)
    pd.DataFrame(rc_rows).to_csv(T / "verifier_risk_coverage.csv", index=False)

    # ---------------------------------------------------------------- deployable engines with their own thresholds
    eng = []
    for col, name in (("dec_v21", "v2.1-structure engine"), ("dec_v22", "v2.2a engine"), ("dec_v22b", "v2.2b engine"), ("dec_v22c", "v2.2c engine"),
                      ("dec_v22_no_abstention", "v2.2 without abstention"),
                      ("dec_v22_no_interval_requirement", "v2.2 without calibrated-interval requirement")):
        m = op_metrics(name, (P[col] == "FLAG").to_numpy(), (P[col] == "ACCEPT").to_numpy(), P, y_all)
        for k, lab in (("claims", "genuine claims"), ("errs", "entry errors"), ("nohist", "no local history"),
                       ("loso", "state unseen by model, history kept")):
            d = R[k][col]
            for dname in ("ACCEPT", "REVIEW", "FLAG"):
                m[f"{lab} {dname.lower()}_pct"] = 100 * (d == dname).mean()
        eng.append(m)
    E = pd.DataFrame(eng)
    E.to_csv(T / "engine_comparison.csv", index=False)
    boot(P, scores)
    groups(R)
    adopt(E)
    print(pd.DataFrame(cal_rows).round(4).to_string())
    print(pd.DataFrame(sc_rows).round(2).to_string())
    print(E.round(2).T.to_string())


def op_metrics(name, flag, acc, P, y_all):
    rel = (P["ape"] <= 0.15).to_numpy()
    review = ~flag & ~acc
    tp = (flag & (y_all == 1)).sum()
    prec = tp / max(flag.sum(), 1)
    rec = tp / max(y_all.sum(), 1)
    return {"verifier": name, "n": len(P), "accept_pct": 100 * acc.mean(), "review_pct": 100 * review.mean(),
            "flag_pct": 100 * flag.mean(), "false_rejection_pct": 100 * (flag & rel).sum() / rel.sum(),
            "false_acceptance_pct": 100 * (acc & (y_all == 1)).sum() / y_all.sum(),
            "unreliable_among_accepted_pct": 100 * y_all[acc].mean() if acc.any() else np.nan,
            "flag_precision_pct": 100 * prec, "flag_recall_pct": 100 * rec,
            "flag_F1_pct": 100 * (2 * prec * rec / (prec + rec) if prec + rec else 0),
            "non_acceptance_recall_pct (FLAG or REVIEW)": 100 * ((~acc) & (y_all == 1)).sum() / y_all.sum(),
            "MAPE_accepted_pct": 100 * P["ape"][acc].mean() if acc.any() else np.nan, "MAPE_all_pct": 100 * P["ape"].mean()}


def boot(P, scores, B=2000):
    rng = np.random.default_rng(2213)
    y = (P["ape"] > 0.3).astype(int).to_numpy()
    cl = pd.factorize(P["state"] + "_" + P["year"].astype(str))[0]
    groups_ = [np.where(cl == g)[0] for g in range(cl.max() + 1)]
    ref = "v2.2b hybrid (vetoes + three-class risk)"
    out = []
    diffs = {k: [] for k in scores if k != ref}
    for _ in range(B):
        idx = np.concatenate([groups_[g] for g in rng.integers(0, len(groups_), len(groups_))])
        if y[idx].min() == y[idx].max():
            continue
        a = roc_auc_score(y[idx], scores[ref][idx])
        for k in diffs:
            diffs[k].append(100 * (a - roc_auc_score(y[idx], scores[k][idx])))
    for k, v in diffs.items():
        v = np.array(v)
        out.append({"comparison": f"{ref} minus {k}", "AUROC_diff_points": float(np.mean(v)),
                    "ci_lo": float(np.quantile(v, 0.025)), "ci_hi": float(np.quantile(v, 0.975))})
    pd.DataFrame(out).to_csv(T / "engine_bootstrap.csv", index=False)


def groups(R):
    P = R["pred"]
    out = []
    for g, lab in ((P["rain_missing"] == 1, "rain missing"), (P["rain_missing"] == 0, "rain observed"),
                   (P["n_prev"] < 3, "< 3 earlier records"), (P["n_prev"] >= 3, "3+ earlier records")):
        for col in ("dec_v21", "dec_v22", "dec_v22b", "dec_v22c"):
            d = P.loc[g, col]
            y = (P.loc[g, "ape"] > 0.3)
            out.append({"group": lab, "engine": col, "n": int(g.sum()), "accept_pct": 100 * (d == "ACCEPT").mean(),
                        "review_pct": 100 * (d == "REVIEW").mean(), "flag_pct": 100 * (d == "FLAG").mean(),
                        "unreliable_rate_pct": 100 * y.mean(),
                        "unreliable_among_accepted_pct": 100 * y[d == "ACCEPT"].mean() if (d == "ACCEPT").any() else np.nan})
    for k, lab in (("nohist", "no local history (simulated new region)"), ("loso", "state unseen by model, history kept")):
        X = R[k]
        for col in ("dec_v21", "dec_v22", "dec_v22b", "dec_v22c"):
            d = X[col]
            y = X["ape"] > 0.3
            out.append({"group": lab, "engine": col, "n": len(X), "accept_pct": 100 * (d == "ACCEPT").mean(),
                        "review_pct": 100 * (d == "REVIEW").mean(), "flag_pct": 100 * (d == "FLAG").mean(),
                        "unreliable_rate_pct": 100 * y.mean(),
                        "unreliable_among_accepted_pct": 100 * y[d == "ACCEPT"].mean() if (d == "ACCEPT").any() else np.nan})
    pd.DataFrame(out).to_csv(T / "engine_by_group.csv", index=False)


def adopt(E):
    e = E.set_index("verifier")
    bs = pd.read_csv(T / "engine_bootstrap.csv").set_index("comparison")
    rows = []
    for cand, score in (("v2.2a engine", None), ("v2.2b engine", "v2.2b hybrid (vetoes + three-class risk)"),
                        ("v2.2c engine", "v2.2b hybrid (vetoes + three-class risk)")):
        rows += _adopt_one(e, cand, bs, score)
    pd.DataFrame(rows).to_csv(T / "engine_adoption.csv", index=False)
    print(pd.DataFrame(rows).to_string())


def _adopt_one(e, cand, bs, score):
    a, b = e.loc[cand], e.loc["v2.1-structure engine"]
    ref = "v2.2b hybrid (vetoes + three-class risk)"
    if score is None:     # v2.2a: all-case risk vs conditional
        key_a = f"{ref} minus v2.2 hybrid (vetoes + all-case risk)"
        key_b = f"{ref} minus v2.1-structure hybrid (vetoes + conditional risk)"
        d = bs.loc[key_b, "AUROC_diff_points"] - bs.loc[key_a, "AUROC_diff_points"]
        ci = d - (bs.loc[key_b, "AUROC_diff_points"] - bs.loc[key_b, "ci_lo"]) - (bs.loc[key_a, "ci_hi"] - bs.loc[key_a, "AUROC_diff_points"])
    else:
        ci = bs.loc[f"{ref} minus v2.1-structure hybrid (vetoes + conditional risk)", "ci_lo"]
    checks = {"false rejection <= 5.5%": a["false_rejection_pct"] <= 5.5,
              "genuine claims flagged <= v2.1 structure": a["genuine claims flag_pct"] <= b["genuine claims flag_pct"],
              "entry errors accepted <= v2.1 structure + 0.5": a["entry errors accept_pct"] <= b["entry errors accept_pct"] + 0.5,
              "no-history FLAG < v2.1 structure": a["no local history flag_pct"] < b["no local history flag_pct"],
              "AUROC diff CI lower bound > -1 point": ci > -1}
    return ([{"candidate": cand, "check": k, "pass": bool(v)} for k, v in checks.items()] +
            [{"candidate": cand, "check": "ADOPT", "pass": bool(all(checks.values()))}])


if __name__ == "__main__":
    main()

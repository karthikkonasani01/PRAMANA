"""v2.3 - compare model-prediction verifiers on development years only (identical saved M6-H predictions).

Data: reports/tables/v22/oof_cases.csv.gz (rolling-origin agent tables, 2004-2017) and oof_nohist.csv.gz (the same
records with all local history removed, agents re-run). 2018-2022 are NOT read here.

Forward chaining, evaluation years Y = 2008..2017:
  inner out-of-fold set: years t in [max(2006, Y-4), Y-1], each predicted by a model fitted on years < t
  final model for Y: fitted on years < Y; Platt calibrator and thresholds fitted on the inner out-of-fold set
Evaluation conditions for year Y (evidence REMOVED, never invented):
  C1 as recorded | C2 rainfall removed from the whole fold (rain deviation and weather stress set missing)
  C3 local history removed (agent outputs re-computed without history) | C4 history and rainfall removed
  C5 soil evidence removed (soil is not a risk input in any candidate; checked to have no effect)
Candidates (risk estimators):
  V0 v2.2 engine exactly (three-class logistic on v2.2 features incl. rainfall; v2.2 thresholds)
  V1 Historical only (1 - Historical score)        V2 conformal only (log interval width)
  V3 weather-independent logistic regression (binary, C = 0.1)
  V4 missingness-aware logistic (rainfall features kept; training doubled with a rainfall-removed copy)
  V5 gradient boosting (HistGradientBoosting, depth 3, weather-independent)
  V6 availability-aware hybrid: the selected estimator + abstention for evidence patterns with too few
     calibration cases (< 100 cases or < 10 unreliable in the inner set) - EngineV23
V1-V5 and V6 use the same policy: Platt calibration; tau_flag = 95th percentile of calibrated risk of reliable inner
cases with history (false rejection <= 5%); tau_accept = largest value with inner false acceptance <= 40%;
ACCEPT also needs sufficient evidence, a calibrated interval and no Historical warning; Part A vetoes FLAG.

SELECTION RULE (fixed before running):
  qualify: in C1 and C2: false rejection <= 5.5%, acceptance coverage >= 50%, unreliable among accepted <= 10%,
           and in C2 false acceptance at least 10 points below V0's.
  choose the simplest qualifier in the order V3 < V4 < V5; a more complex qualifier replaces it only if its C1
  AUROC is higher with a bootstrap 95% CI lower bound > 0, or its C2 false acceptance is lower by >= 5 points.
  V6 is adopted on top if, in C1, it changes coverage by <= 2 points and false acceptance by <= 1 point
  (abstention for unsupported patterns is then free); otherwise the plain selected estimator is used.
  If no candidate qualifies, v2.2 is retained.
Outputs: reports/tables/v23/cand_*.csv(.gz), reports/tables/v23/selection.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pramana.engine.v22 import EngineV22, RiskModelV22, V22Settings  # noqa: E402
from pramana.engine.v23 import RiskModelV23, _b, availability_pattern  # noqa: E402

T = ROOT / "reports" / "tables"
OUT = T / "v23"
EVAL = range(2008, 2018)
TARGET_FA, FR_TARGET = 0.40, 0.05
MIN_PATTERN_N, MIN_PATTERN_POS = 100, 10


def remove_rain(t):
    t = t.copy()
    t["in_rain_dep_pct"] = np.nan
    t["weather_stress"] = np.nan
    return t


def remove_soil(t):
    t = t.copy()
    for c in ("s_soil", "c_soil", "in_soil_ph", "in_soil_oc_pct", "in_soil_clay_pct"):
        t[c] = np.nan
    return t


class Score:
    """single-column 'risk' scores for V1 / V2, mapped to probabilities by the same Platt step"""
    def __init__(self, kind):
        self.kind = kind

    def fit(self, t, ape, sample_weight=None):
        self.calibrator_ = None
        return self

    def raw_risk(self, t):
        if self.kind == "hist":
            return (1 - pd.to_numeric(t["s_historical"], errors="coerce")).fillna(0.5).clip(1e-4, 1 - 1e-4).to_numpy()
        w = np.log(t["rel_width"].clip(lower=1e-3)).to_numpy()
        return 1 / (1 + np.exp(-(w + 1)))

    calibrate = RiskModelV23.calibrate
    predict_risk = RiskModelV23.predict_risk


def make(name):
    return {"V1": lambda: Score("hist"), "V2": lambda: Score("width"),
            "V3": lambda: RiskModelV23("logistic", "binary", 0.1, weather=False),
            "V4": lambda: RiskModelV23("logistic", "binary", 0.1, weather=True),
            "V5": lambda: RiskModelV23("hgb", "binary", weather=False)}[name]()


def fit_model(name, tr):
    m = make(name)
    if name == "V4":                      # missingness-aware: every training record also seen without rainfall
        aug = pd.concat([tr, remove_rain(tr)], ignore_index=True)
        return m.fit(aug, aug["ape"])
    return m.fit(tr, tr["ape"])


def masks(t):
    n_prev = pd.to_numeric(t["in_n_prev"], errors="coerce").fillna(0).to_numpy()
    has_hist = (n_prev >= 1) & (t["c_historical"].fillna(0).to_numpy() >= 0.3)
    suff = has_hist & (t["ood"].fillna(1).to_numpy() < 1) & (t["interval_calibrated"].fillna(0).to_numpy() >= 0.5)
    veto = np.zeros(len(t), bool)
    for a in ("historical", "crop_requirement", "weather", "soil"):
        veto |= _b(t[f"crit_{a}"])
    return has_hist, suff, _b(t["warn_historical"]), veto


def thresholds(risk, t):
    ape = t["ape"].to_numpy()
    has_hist, suff, hw, veto = masks(t)
    rel, bad = ape <= 0.15, ape > 0.30
    tf = float(np.quantile(risk[rel & has_hist], 1 - FR_TARGET))
    cand = np.unique(np.concatenate([[0.0], np.sort(risk)]))
    ok = [c for c in cand if c < tf and ((bad & suff & ~hw & ~veto & (risk <= c)).sum() / max(bad.sum(), 1)) <= TARGET_FA]
    return float(max(ok)) if ok else 0.0, tf


def decide(risk, t, ta, tf, supported=None):
    has_hist, suff, hw, veto = masks(t)
    sup = np.ones(len(t), bool) if supported is None else supported
    d = np.full(len(t), "REVIEW", dtype=object)
    d[has_hist & sup & (risk >= tf)] = "FLAG"
    d[suff & sup & (risk <= ta) & ~hw & (d != "FLAG")] = "ACCEPT"
    d[veto] = "FLAG"
    return d


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    D = pd.read_csv(T / "v22" / "oof_cases.csv.gz", low_memory=False)
    NH = pd.read_csv(T / "v22" / "oof_nohist.csv.gz", low_memory=False)
    assert D["year"].max() <= 2017 and NH["year"].max() <= 2017
    for t in (D, NH):
        t["y_model"] = np.sqrt(t["y_lo"] * t["y_hi"])
    names = ["V1", "V2", "V3", "V4", "V5"]
    rows, runtime, cal_rows, sel_inputs = [], {n: 0.0 for n in names + ["V0"]}, [], {}
    for Y in EVAL:
        tr = D[D.year < Y]
        conds = {"C1 as recorded": D[D.year == Y], "C2 rainfall removed": remove_rain(D[D.year == Y]),
                 "C3 history removed": NH[NH.year == Y], "C4 history + rainfall removed": remove_rain(NH[NH.year == Y]),
                 "C5 soil removed": remove_soil(D[D.year == Y])}
        # ---- V0: v2.2 exactly
        t0 = time.time()
        r22 = RiskModelV22(C=0.1, target="three_class").fit(tr, tr["ape"])
        rel = tr["ape"] <= 0.15
        elig = (tr["in_n_prev"].fillna(0) >= 1) & (tr["c_historical"].fillna(0) >= 0.3)
        cl_tr = None
        s22 = V22Settings(tau_accept=float((tr["ape"] > 0.3).mean()),
                          tau_flag=float(np.quantile(r22.predict_risk(tr[rel & elig]), 0.95)), z_flag=99.0,
                          abstain_rule="no_history", claim_max_risk=True)
        e22 = EngineV22(r22, s22)
        for cn, te in conds.items():
            sc = e22.score_table(te)
            rows.append(pack(te, "V0", cn, sc["risk"].to_numpy(), sc["decision"].to_numpy(), Y, s22.tau_accept, s22.tau_flag, None))
        runtime["V0"] += time.time() - t0
        # ---- V1..V5 with the common calibration + policy
        inner_years = [t for t in range(max(2006, Y - 4), Y)]
        for n in names:
            t0 = time.time()
            inner = []
            for t in inner_years:
                m_t = fit_model(n, D[D.year < t])
                x = D[D.year == t].copy()
                x["raw"] = m_t.raw_risk(x)
                inner.append(x)
            I = pd.concat(inner, ignore_index=True)
            m = fit_model(n, tr)
            cal = LogisticRegression(C=1e6).fit(logit(I["raw"].to_numpy())[:, None], (I["ape"] > 0.3).astype(int))
            iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(I["raw"].to_numpy(), (I["ape"] > 0.3).astype(int))
            ri = cal.predict_proba(logit(I["raw"].to_numpy())[:, None])[:, 1]
            ta, tf = thresholds(ri, I)
            pat_i = availability_pattern(I)
            cnt = pd.DataFrame({"p": pat_i, "y": I["ape"] > 0.3}).groupby("p")["y"].agg(["size", "sum"])
            supported_patterns = cnt[(cnt["size"] >= MIN_PATTERN_N) & (cnt["sum"] >= MIN_PATTERN_POS)].index.tolist()
            for cn, te in conds.items():
                raw = m.raw_risk(te)
                r = cal.predict_proba(logit(raw)[:, None])[:, 1]
                rows.append(pack(te, n, cn, r, decide(r, te, ta, tf), Y, ta, tf, raw, iso.predict(raw)))
                sup = np.isin(availability_pattern(te).to_numpy(), supported_patterns)
                rows.append(pack(te, n + "+V6", cn, r, decide(r, te, ta, tf, sup), Y, ta, tf, raw, iso.predict(raw)))
            runtime[n] += time.time() - t0
        print(f"Y={Y} done", flush=True)
    R = pd.concat(rows, ignore_index=True)
    R.to_csv(OUT / "cand_cases.csv.gz", index=False)
    pd.Series(runtime, name="seconds_total_fit_and_predict_10_folds").to_csv(OUT / "cand_runtime.csv")
    summarise(R, runtime)


def logit(r):
    r = np.clip(r, 1e-6, 1 - 1e-6)
    return np.log(r / (1 - r))


def pack(te, name, cond, risk, dec, Y, ta, tf, raw=None, iso=None):
    has_hist, suff, hw, veto = masks(te)
    out = te[["state", "crop", "season", "year", "yield_t_ha", "y_pred", "ape"]].copy()
    out["candidate"], out["condition"], out["risk"], out["decision"] = name, cond, risk, dec
    out["risk_uncalibrated"] = raw if raw is not None else risk
    out["risk_isotonic"] = iso if iso is not None else np.nan
    out["veto"], out["pattern"], out["tau_accept"], out["tau_flag"] = veto, availability_pattern(te).to_numpy(), ta, tf
    return out


def ece(y, p, bins=10):
    if len(y) == 0:
        return np.nan
    edges = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    return float(sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean() for b in np.unique(idx)))


def metrics(g):
    ape, d = g["ape"].to_numpy(), g["decision"].to_numpy()
    y, rel = ape > 0.3, ape <= 0.15
    score = np.where(g["veto"].to_numpy(), 1.0, g["risk"].to_numpy())
    acc, fl = d == "ACCEPT", d == "FLAG"
    tp = (fl & y).sum()
    prec, rec = tp / max(fl.sum(), 1), tp / max(y.sum(), 1)
    order = np.argsort(score, kind="stable")
    cum = np.cumsum(y[order]) / np.arange(1, len(y) + 1)
    p = np.clip(g["risk"].to_numpy(), 1e-6, 1 - 1e-6)
    return pd.Series({
        "n": len(g), "unreliable": int(y.sum()),
        "AUROC": 100 * roc_auc_score(y, score) if 0 < y.sum() < len(y) else np.nan,
        "AUPRC": 100 * average_precision_score(y, score) if y.sum() else np.nan,
        "Brier": brier_score_loss(y, p), "log_loss": log_loss(y, p, labels=[0, 1]), "ECE": ece(y.astype(float), p),
        "mean_risk": p.mean(), "event_rate": y.mean(),
        "accept_pct": 100 * acc.mean(), "review_pct": 100 * (d == "REVIEW").mean(), "flag_pct": 100 * fl.mean(),
        "false_rejection_pct": 100 * (fl & rel).sum() / max(rel.sum(), 1),
        "false_acceptance_pct": 100 * (acc & y).sum() / max(y.sum(), 1),
        "non_acceptance_recall_pct": 100 * (~acc & y).sum() / max(y.sum(), 1),
        "flag_precision_pct": 100 * prec, "flag_recall_pct": 100 * rec,
        "flag_F1_pct": 100 * (2 * prec * rec / (prec + rec) if prec + rec else 0.0),
        "unreliable_among_accepted_pct": 100 * y[acc].mean() if acc.any() else np.nan,
        "MAPE_accepted_pct": 100 * ape[acc].mean() if acc.any() else np.nan, "MAPE_all_pct": 100 * ape.mean(),
        "AURC_pct": 100 * cum.mean()})


def matched(g, coverage):
    ape = g["ape"].to_numpy()
    y, rel = ape > 0.3, ape <= 0.15
    score = np.where(g["veto"].to_numpy(), 1.0, g["risk"].to_numpy())
    order = np.argsort(score, kind="stable")
    acc = np.zeros(len(g), bool)
    acc[order[: int(round(coverage * len(g)))]] = True
    tf = np.quantile(score[rel], 1 - FR_TARGET)
    fl = score > tf
    return pd.Series({"matched_coverage_pct": 100 * coverage, "false_acceptance_pct": 100 * (acc & y).sum() / y.sum(),
                      "unreliable_among_accepted_pct": 100 * y[acc].mean(), "MAPE_accepted_pct": 100 * ape[acc].mean(),
                      "flag_recall_at_FR5_pct": 100 * (fl & y).sum() / y.sum(),
                      "flag_precision_at_FR5_pct": 100 * (fl & y).sum() / max(fl.sum(), 1)})


def boot_diff(R, cond, a, b, B=1000, seed=2303):
    """paired cluster bootstrap (state-year) of metric differences a - b"""
    A = R[(R.candidate == a) & (R.condition == cond)].reset_index(drop=True)
    Bf = R[(R.candidate == b) & (R.condition == cond)].reset_index(drop=True)
    assert (A[["state", "crop", "season", "year"]].values == Bf[["state", "crop", "season", "year"]].values).all()
    cl = pd.factorize(A["state"] + "_" + A["year"].astype(str))[0]
    groups = [np.where(cl == g)[0] for g in range(cl.max() + 1)]
    rng = np.random.default_rng(seed)
    out = {"AUROC": [], "false_acceptance_pct": [], "non_acceptance_recall_pct": [], "accept_pct": [], "false_rejection_pct": []}
    for _ in range(B):
        idx = np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])
        ma, mb = metrics(A.iloc[idx]), metrics(Bf.iloc[idx])
        for k in out:
            out[k].append(ma[k] - mb[k])
    return {k: (float(np.nanmean(v)), float(np.nanquantile(v, 0.025)), float(np.nanquantile(v, 0.975))) for k, v in out.items()}


def summarise(R, runtime):
    M = R.groupby(["condition", "candidate"]).apply(metrics, include_groups=False).reset_index()
    M["runtime_s_10_folds"] = M["candidate"].map(lambda c: runtime[c.split("+")[0]])
    M.to_csv(OUT / "cand_metrics.csv", index=False)
    v0cov = float(M[(M.candidate == "V0") & (M.condition == "C1 as recorded")]["accept_pct"].iloc[0]) / 100
    MM = R.groupby(["condition", "candidate"]).apply(lambda g: matched(g, v0cov), include_groups=False).reset_index()
    MM.to_csv(OUT / "cand_matched.csv", index=False)
    # confusion matrices (label x decision)
    R["label"] = np.where(R["ape"] <= 0.15, "reliable", np.where(R["ape"] > 0.3, "unreliable", "borderline"))
    pd.crosstab([R["condition"], R["candidate"], R["label"]], R["decision"]).to_csv(OUT / "cand_confusion.csv")
    # calibration: uncalibrated / Platt / isotonic, by crop, year, pattern (C1 and C2)
    cal = []
    for (cond, cand), g in R[R.candidate.isin(["V3", "V4", "V5"])].groupby(["condition", "candidate"]):
        y = (g["ape"] > 0.3).to_numpy().astype(float)
        for col, lab in (("risk_uncalibrated", "uncalibrated"), ("risk", "Platt"), ("risk_isotonic", "isotonic")):
            p = np.clip(g[col].to_numpy(), 1e-6, 1 - 1e-6)
            cal.append({"condition": cond, "candidate": cand, "calibration": lab, "group": "all", "n": len(g), "positives": int(y.sum()),
                        "mean_pred": p.mean(), "observed": y.mean(), "Brier": brier_score_loss(y, p), "log_loss": log_loss(y, p, labels=[0, 1]), "ECE": ece(y, p)})
        for by in ("crop", "year", "pattern"):
            for k, h in g.groupby(by):
                y = (h["ape"] > 0.3).to_numpy().astype(float)
                p = np.clip(h["risk"].to_numpy(), 1e-6, 1 - 1e-6)
                cal.append({"condition": cond, "candidate": cand, "calibration": "Platt", "group": f"{by}={k}", "n": len(h),
                            "positives": int(y.sum()), "mean_pred": p.mean(), "observed": y.mean(), "Brier": brier_score_loss(y, p),
                            "log_loss": log_loss(y, p, labels=[0, 1]) if 0 < y.sum() < len(y) else np.nan,
                            "ECE": ece(y, p, bins=5), "assessable": bool(y.sum() >= 10)})
    pd.DataFrame(cal).to_csv(OUT / "cand_calibration.csv", index=False)
    # risk-coverage curves
    rc = []
    for (cond, cand), g in R.groupby(["condition", "candidate"]):
        score = np.where(g["veto"].to_numpy(), 1.0, g["risk"].to_numpy())
        y = (g["ape"] > 0.3).to_numpy()
        order = np.argsort(score, kind="stable")
        for c in np.arange(0.05, 1.001, 0.05):
            k = int(round(c * len(g)))
            rc.append({"condition": cond, "candidate": cand, "coverage": round(c, 2), "unreliable_among_accepted_pct": 100 * y[order[:k]].mean(),
                       "MAPE_accepted_pct": 100 * g["ape"].to_numpy()[order[:k]].mean()})
    pd.DataFrame(rc).to_csv(OUT / "cand_risk_coverage.csv", index=False)
    # ---- selection
    get = lambda c, k: M[(M.candidate == c) & (M.condition == k)].iloc[0]  # noqa: E731
    v0c2 = get("V0", "C2 rainfall removed")
    qual = {}
    for c in ("V3", "V4", "V5"):
        ok = True
        for k in ("C1 as recorded", "C2 rainfall removed"):
            m = get(c, k)
            ok &= (m.false_rejection_pct <= 5.5) and (m.accept_pct >= 50) and (m.unreliable_among_accepted_pct <= 10)
        ok &= get(c, "C2 rainfall removed").false_acceptance_pct <= v0c2.false_acceptance_pct - 10
        qual[c] = bool(ok)
    chosen, notes = None, []
    boots = {}
    for c in ("V3", "V4", "V5"):
        boots[c] = boot_diff(R, "C1 as recorded", c, "V0")
    for c in ("V3", "V4", "V5"):
        if not qual[c]:
            continue
        if chosen is None:
            chosen = c
            continue
        b = boot_diff(R, "C1 as recorded", c, chosen)
        boots[f"{c} vs {chosen}"] = b
        better_auc = b["AUROC"][1] > 0
        better_fa = get(c, "C2 rainfall removed").false_acceptance_pct <= get(chosen, "C2 rainfall removed").false_acceptance_pct - 5
        notes.append(f"{c} vs {chosen}: AUROC CI lower {b['AUROC'][1]:.2f}, C2 FA {get(c, 'C2 rainfall removed').false_acceptance_pct:.1f} vs "
                     f"{get(chosen, 'C2 rainfall removed').false_acceptance_pct:.1f}")
        if better_auc or better_fa:
            chosen = c
    v6 = None
    if chosen:
        a, b = get(chosen + "+V6", "C1 as recorded"), get(chosen, "C1 as recorded")
        v6 = bool(abs(a.accept_pct - b.accept_pct) <= 2 and abs(a.false_acceptance_pct - b.false_acceptance_pct) <= 1)
    sel = {"qualified": qual, "chosen_estimator": chosen, "adopt_V6_pattern_abstention": v6, "notes": notes,
           "bootstrap_vs_V0_C1": boots, "v0_C1_coverage_used_for_matching": v0cov}
    (OUT / "selection.json").write_text(json.dumps(sel, indent=1))
    pd.set_option("display.width", 250)
    cols = ["condition", "candidate", "AUROC", "AUPRC", "Brier", "ECE", "mean_risk", "event_rate", "accept_pct", "review_pct", "flag_pct",
            "false_rejection_pct", "false_acceptance_pct", "non_acceptance_recall_pct", "flag_recall_pct", "unreliable_among_accepted_pct",
            "MAPE_accepted_pct", "AURC_pct"]
    print(M[cols].round(2).to_string(index=False))
    print(json.dumps(sel, indent=1))


if __name__ == "__main__":
    main()

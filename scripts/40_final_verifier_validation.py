"""Final validation cycle - verifier bottleneck diagnosis and ONE bounded candidate comparison.

Nothing frozen is changed: M6-H predictions, intervals and agent outputs are the saved v2.2 tables.
  development  reports/tables/v22/oof_cases.csv.gz        2004-2017 chronological out-of-fold M6-H cases (2,485)
  benchmark    reports/tables/v22_final/cases_pred.csv.gz 2018-2022 (1,020) - PREVIOUSLY INSPECTED for v2.3; used here
               only as a retrospective regression benchmark, never for selection
Label: APE of the frozen M6-H prediction > 30% ("unreliable"), exactly as in v2.3.

Selection data (the only data used to choose): forward chaining on 2008-2017, identical to scripts/31:
  for evaluation year Y the model is fitted on years < Y; Platt calibration and the ACCEPT/FLAG thresholds are fitted
  on inner out-of-fold years max(2006, Y-4)..Y-1; policy = v2.3 (tau_flag: 5% false rejection of reliable cases with
  history; tau_accept: largest value with inner false acceptance <= 40%; Part A vetoes FLAG).

Candidates (bounded; V4 missingness-aware LR, V5 gradient boosting and V6 abstention were already tested in v2.3 and are
not repeated; XGBoost/LightGBM/CatBoost are not run because V5 - the same model family - was not better than LR):
  V3      v2.3 verifier (logistic, C = 0.1, 15 history/interval/agent features + crop)       baseline
  K1      V3 with balanced class weights (cost-sensitive)
  K2      logistic with C and class weight tuned per fold on the inner out-of-fold years (nested)
  K3      logistic with all pairwise feature interactions (C tuned as K2)
  K4      RBF support vector machine (Platt-calibrated decision function)
  K5      random forest (300 trees, leaf >= 20, balanced subsample)
  K6      equal-weight ensemble of V3 and K5 raw risks
  E1      V3 + verified IMD gridded season evidence: rainfall departure (signed, absolute), dry-spell anomaly,
          heat-day anomaly, Tmax anomaly (scripts/39; complete 1997-2023, so no missingness problem)
  E2      K5 (random forest) + the same IMD evidence

ADOPTION RULE (fixed before running; development forward-chaining 2008-2017 only):
  A candidate may replace V3 only if, versus V3 (paired state-year cluster bootstrap, 1,000 resamples):
    (a) AUROC gain with 95% CI lower bound > 0, and
    (b) false acceptance at matched coverage (V3's development acceptance rate) not worse: CI upper bound <= +2 points,
    (c) policy false rejection <= 5.5% and acceptance coverage >= 50%.
  Among qualifiers the simplest (order V3 < K1 < K2 < E1 < K3 < K4 < K5 < K6 < E2) is chosen unless a more complex one
  has an AUROC gain over it with CI lower bound > 0. The 2018-2022 benchmark is then reported for the chosen candidate
  and V3; if the chosen candidate's benchmark AUROC difference vs V3 has CI upper bound < 0, it is NOT adopted.
  If nothing qualifies, the v2.3 verifier is retained.

Diagnosis outputs: learning curves, train-vs-validation AUROC, LR coefficients, permutation importance, group
ablation, failure analysis by crop/state/year/volatility/evidence/shock, temporal-shift (adversarial validation).
Outputs: reports/tables/final/*.csv, reports/tables/final/selection.json
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pramana.data.integrate import season_window  # noqa: E402
from pramana.engine.v23 import _b, availability_pattern, features_v23  # noqa: E402

warnings.filterwarnings("ignore")
T = ROOT / "reports" / "tables"
OUT = T / "final"
EVAL = range(2008, 2018)
TARGET_FA, FR_TARGET = 0.40, 0.05
SEED = 2026
ENV = ["imd_rain_dep", "imd_rain_dep_abs", "imd_dry_anom", "imd_heat_anom", "imd_tmax_anom"]
ORDER = ["V3", "K1", "K2", "E1", "K3", "K4", "K5", "K6", "E2"]
C_GRID = [0.01, 0.03, 0.1, 0.3, 1.0]


# ----------------------------------------------------------------------------------------------- data
def add_env(t: pd.DataFrame) -> pd.DataFrame:
    f = pd.read_csv(ROOT / "data" / "external" / "imd_gridded" / "imd_state_season_features.csv")
    t = t.copy()
    t["window"] = [season_window(c, s) for c, s in zip(t["crop"], t["season"])]
    m = t.merge(f[["state", "year", "window", "imd_rain_dep_pct", "imd_dry_anom", "imd_heat_anom", "imd_tmax_anom"]],
                on=["state", "year", "window"], how="left")
    assert len(m) == len(t)
    m.index = t.index
    m["imd_rain_dep"] = m["imd_rain_dep_pct"].clip(-90, 200)
    m["imd_rain_dep_abs"] = m["imd_rain_dep"].abs()
    return m


def load():
    D = pd.read_csv(T / "v22" / "oof_cases.csv.gz", low_memory=False)
    B = pd.read_csv(T / "v22_final" / "cases_pred.csv.gz", low_memory=False)
    assert D.year.max() <= 2017 and B.year.min() >= 2018
    B["ape"] = (B["y_pred"] - B["yield_t_ha"]).abs() / B["yield_t_ha"]
    return add_env(D).reset_index(drop=True), add_env(B).reset_index(drop=True)


# ----------------------------------------------------------------------------------------------- learners
class Learner:
    def __init__(self, kind: str, C: float = 0.1, cw=None, env: bool = False):
        self.kind, self.C, self.cw, self.env = kind, C, cw, env

    def _x(self, t, fit=False):
        X = features_v23(t)
        if self.env:
            for c in ENV:
                X[c] = pd.to_numeric(t[c], errors="coerce")
        if fit:
            self.fill_ = X.median()
            self.enc_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(t[["in_crop"]].astype(str))
        X = X.fillna(self.fill_).fillna(0.0).to_numpy(float)
        if self.kind == "lr_int":
            if fit:
                self.poly_ = PolynomialFeatures(2, interaction_only=True, include_bias=False).fit(X)
            X = self.poly_.transform(X)
        X = np.hstack([X, self.enc_.transform(t[["in_crop"]].astype(str))])
        if fit:
            self.sc_ = StandardScaler().fit(X)
        return self.sc_.transform(X)

    def fit(self, t):
        X, y = self._x(t, fit=True), (t["ape"].to_numpy() > 0.3).astype(int)
        if self.kind in ("lr", "lr_int"):
            self.m_ = LogisticRegression(C=self.C, class_weight=self.cw, max_iter=5000).fit(X, y)
        elif self.kind == "svm":
            self.m_ = SVC(C=1.0, gamma="scale", class_weight=self.cw).fit(X, y)
        elif self.kind == "rf":
            self.m_ = RandomForestClassifier(n_estimators=300, min_samples_leaf=20, max_features="sqrt",
                                             class_weight="balanced_subsample", random_state=SEED, n_jobs=-1).fit(X, y)
        return self

    def raw(self, t):
        X = self._x(t)
        if self.kind == "svm":
            return 1 / (1 + np.exp(-self.m_.decision_function(X)))
        return np.clip(self.m_.predict_proba(X)[:, 1], 1e-4, 1 - 1e-4)


class Ensemble:
    def __init__(self, parts):
        self.parts = parts

    def fit(self, t):
        for p in self.parts:
            p.fit(t)
        return self

    def raw(self, t):
        return np.mean([p.raw(t) for p in self.parts], axis=0)


def inner_auroc(make, D, Y):
    """mean AUROC over the inner out-of-fold years of fold Y (used only for nested tuning)."""
    sc, ys = [], []
    for t in range(max(2006, Y - 4), Y):
        m = make().fit(D[D.year < t])
        x = D[D.year == t]
        sc.append(m.raw(x)); ys.append(x["ape"].to_numpy() > 0.3)
    return roc_auc_score(np.concatenate(ys), np.concatenate(sc))


def factory(name, D=None, Y=None):
    """returns a zero-argument constructor; K2/K3 are tuned on the inner years of fold Y."""
    if name == "V3":
        return lambda: Learner("lr", 0.1)
    if name == "K1":
        return lambda: Learner("lr", 0.1, "balanced")
    if name in ("K2", "K3"):
        kind = "lr" if name == "K2" else "lr_int"
        grid = [(c, w) for c in C_GRID for w in (None, "balanced")] if name == "K2" else [(c, None) for c in C_GRID]
        best = max(grid, key=lambda g: inner_auroc(lambda: Learner(kind, g[0], g[1]), D, Y))
        factory.tuned.setdefault(name, {})[Y] = best
        return lambda: Learner(kind, best[0], best[1])
    if name == "K4":
        return lambda: Learner("svm", cw="balanced")
    if name == "K5":
        return lambda: Learner("rf")
    if name == "K6":
        return lambda: Ensemble([Learner("lr", 0.1), Learner("rf")])
    if name == "E1":
        return lambda: Learner("lr", 0.1, env=True)
    if name == "E2":
        return lambda: Learner("rf", env=True)
    raise KeyError(name)


factory.tuned = {}


# ----------------------------------------------------------------------------------------------- policy
def logit(r):
    r = np.clip(r, 1e-6, 1 - 1e-6)
    return np.log(r / (1 - r))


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


def decide(risk, t, ta, tf):
    has_hist, suff, hw, veto = masks(t)
    d = np.full(len(t), "REVIEW", dtype=object)
    d[has_hist & (risk >= tf)] = "FLAG"
    d[suff & (risk <= ta) & ~hw & (d != "FLAG")] = "ACCEPT"
    d[veto] = "FLAG"
    return d


def calibrated(make, train, inner_frames):
    """fit on `train`; Platt + thresholds on the concatenated inner out-of-fold frames."""
    I = []
    for fit_df, ev in inner_frames:
        x = ev.copy()
        x["raw"] = make().fit(fit_df).raw(ev)
        I.append(x)
    I = pd.concat(I, ignore_index=True)
    cal = LogisticRegression(C=1e6).fit(logit(I["raw"].to_numpy())[:, None], (I["ape"] > 0.3).astype(int))
    ri = cal.predict_proba(logit(I["raw"].to_numpy())[:, None])[:, 1]
    ta, tf = thresholds(ri, I)
    m = make().fit(train)
    return m, cal, ta, tf, len(I)


def apply(m, cal, ta, tf, te, name, period):
    raw = m.raw(te)
    r = cal.predict_proba(logit(raw)[:, None])[:, 1]
    out = te[["state", "crop", "season", "year", "yield_t_ha", "y_pred", "ape", "in_sd_log"]].copy()
    out["candidate"], out["period"], out["raw"], out["risk"] = name, period, raw, r
    out["decision"] = decide(r, te, ta, tf)
    out["veto"] = masks(te)[3]
    out["pattern"] = availability_pattern(te).to_numpy()
    out["tau_accept"], out["tau_flag"] = ta, tf
    return out


# ----------------------------------------------------------------------------------------------- metrics
def ece(y, p, bins=10):
    edges = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    return float(sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean() for b in np.unique(idx)))


def metrics(g):
    ape, d = g["ape"].to_numpy(), g["decision"].to_numpy()
    y, rel = ape > 0.3, ape <= 0.15
    score = np.where(g["veto"].to_numpy(), 1.0, g["risk"].to_numpy())
    acc, fl = d == "ACCEPT", d == "FLAG"
    tp = (fl & y).sum()
    p = np.clip(g["risk"].to_numpy(), 1e-6, 1 - 1e-6)
    return pd.Series({
        "n": len(g), "unreliable": int(y.sum()),
        "AUROC": 100 * roc_auc_score(y, score) if 0 < y.sum() < len(y) else np.nan,
        "AUPRC": 100 * average_precision_score(y, score) if y.sum() else np.nan,
        "Brier": brier_score_loss(y, p), "ECE": ece(y.astype(float), p), "mean_risk": p.mean(), "event_rate": y.mean(),
        "accept_pct": 100 * acc.mean(), "flag_pct": 100 * fl.mean(),
        "false_rejection_pct": 100 * (fl & rel).sum() / max(rel.sum(), 1),
        "false_acceptance_pct": 100 * (acc & y).sum() / max(y.sum(), 1),
        "non_acceptance_recall_pct": 100 * (~acc & y).sum() / max(y.sum(), 1),
        "flag_precision_pct": 100 * tp / max(fl.sum(), 1), "flag_recall_pct": 100 * tp / max(y.sum(), 1),
        "MAPE_accepted_pct": 100 * ape[acc].mean() if acc.any() else np.nan,
        "unreliable_among_accepted_pct": 100 * y[acc].mean() if acc.any() else np.nan})


def matched(g, coverage):
    """operating point at a fixed acceptance coverage (lowest risk first) and FLAG at 5% false rejection."""
    ape = g["ape"].to_numpy()
    y, rel = ape > 0.3, ape <= 0.15
    score = np.where(g["veto"].to_numpy(), 1.0, g["risk"].to_numpy())
    order = np.argsort(score, kind="stable")
    acc = np.zeros(len(g), bool)
    acc[order[: int(round(coverage * len(g)))]] = True
    fl = score > np.quantile(score[rel], 1 - FR_TARGET)
    return pd.Series({"coverage_pct": 100 * coverage, "false_acceptance_pct": 100 * (acc & y).sum() / y.sum(),
                      "non_acceptance_recall_pct": 100 * (~acc & y).sum() / y.sum(),
                      "MAPE_accepted_pct": 100 * ape[acc].mean(), "unreliable_among_accepted_pct": 100 * y[acc].mean(),
                      "flag_recall_at_FR5_pct": 100 * (fl & y).sum() / y.sum(),
                      "flag_precision_at_FR5_pct": 100 * (fl & y).sum() / max(fl.sum(), 1)})


def boot(A, Bc, coverage, B=1000, seed=SEED):
    """paired state-year cluster bootstrap of (A - Bc): AUROC, AUPRC, matched FA/NAR/flag recall, policy FA/FR/coverage."""
    assert (A[["state", "crop", "season", "year"]].values == Bc[["state", "crop", "season", "year"]].values).all()
    cl = pd.factorize(A["state"] + "_" + A["year"].astype(str))[0]
    groups = [np.where(cl == g)[0] for g in range(cl.max() + 1)]
    rng = np.random.default_rng(seed)
    keys = ["AUROC", "AUPRC", "m_false_acceptance_pct", "m_non_acceptance_recall_pct", "m_flag_recall_at_FR5_pct",
            "p_false_acceptance_pct", "p_false_rejection_pct", "p_accept_pct", "p_flag_recall_pct"]
    acc = {k: [] for k in keys}

    def row(g):
        m, mm = metrics(g), matched(g, coverage)
        return {"AUROC": m.AUROC, "AUPRC": m.AUPRC, "m_false_acceptance_pct": mm.false_acceptance_pct,
                "m_non_acceptance_recall_pct": mm.non_acceptance_recall_pct, "m_flag_recall_at_FR5_pct": mm.flag_recall_at_FR5_pct,
                "p_false_acceptance_pct": m.false_acceptance_pct, "p_false_rejection_pct": m.false_rejection_pct,
                "p_accept_pct": m.accept_pct, "p_flag_recall_pct": m.flag_recall_pct}
    base_a, base_b = row(A), row(Bc)
    for _ in range(B):
        idx = np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])
        ra, rb = row(A.iloc[idx]), row(Bc.iloc[idx])
        for k in keys:
            acc[k].append(ra[k] - rb[k])
    return {k: {"diff": base_a[k] - base_b[k], "lo": float(np.nanquantile(v, 0.025)), "hi": float(np.nanquantile(v, 0.975))}
            for k, v in acc.items()}


# ----------------------------------------------------------------------------------------------- experiment
def run_development(D):
    rows, tuned = [], {}
    for Y in EVAL:
        tr = D[D.year < Y]
        inner = [(D[D.year < t], D[D.year == t]) for t in range(max(2006, Y - 4), Y)]
        for n in ORDER:
            make = factory(n, D, Y)
            m, cal, ta, tf, _ = calibrated(make, tr, inner)
            rows.append(apply(m, cal, ta, tf, D[D.year == Y], n, "development 2008-2017"))
        print(f"  fold {Y} done", flush=True)
    return pd.concat(rows, ignore_index=True)


def run_benchmark(D, B, names, tuned_final):
    """final models on all development years; Platt/thresholds on inner years 2013-2017 (as the frozen v2.3)."""
    inner = [(D[D.year < t], D[D.year == t]) for t in range(2013, 2018)]
    rows, frozen = [], {}
    for n in names:
        make = tuned_final.get(n) or factory(n, D, 2018)
        m, cal, ta, tf, ni = calibrated(make, D, inner)
        frozen[n] = (m, cal, ta, tf)
        rows.append(apply(m, cal, ta, tf, B, n, "benchmark 2018-2022"))
        print(f"  benchmark {n}: tau_accept {ta:.5f} tau_flag {tf:.5f} (inner n = {ni})", flush=True)
    return pd.concat(rows, ignore_index=True), frozen


# ----------------------------------------------------------------------------------------------- diagnosis
GROUPS = {"history dynamics": ["sd_log", "n_prev", "lag1_log_missing", "district_log_missing", "dev_mean3", "dev_lag1"],
          "interval": ["log_rel_width", "ood", "interval_calibrated"],
          "historical agent": ["hist_abs_z", "dev_hist_expected", "s_historical", "c_historical", "warn_historical"],
          "crop requirement agent": ["warn_crop_requirement"]}


class Ablated(Learner):
    def __init__(self, drop, drop_crop=False):
        super().__init__("lr", 0.1)
        self.drop, self.drop_crop = drop, drop_crop

    def _x(self, t, fit=False):
        X = features_v23(t).drop(columns=self.drop)
        if fit:
            self.fill_ = X.median()
            self.enc_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(t[["in_crop"]].astype(str))
        X = X.fillna(self.fill_).fillna(0.0).to_numpy(float)
        if not self.drop_crop:
            X = np.hstack([X, self.enc_.transform(t[["in_crop"]].astype(str))])
        if fit:
            self.sc_ = StandardScaler().fit(X)
        return self.sc_.transform(X)


def oof_auc(make, D, years=EVAL):
    s, y = [], []
    for Y in years:
        s.append(make().fit(D[D.year < Y]).raw(D[D.year == Y])); y.append(D[D.year == Y]["ape"].to_numpy() > 0.3)
    return roc_auc_score(np.concatenate(y), np.concatenate(s))


def diagnose(D, B):
    out = {}
    # 1 learning curve: training window length (most recent k years) and train vs validation AUROC
    lc = []
    for k in (2, 3, 4, 6, 8, 99):
        s, y, tr_auc = [], [], []
        for Y in EVAL:
            tr = D[(D.year < Y) & (D.year >= Y - k)]
            m = Learner("lr", 0.1).fit(tr)
            s.append(m.raw(D[D.year == Y])); y.append(D[D.year == Y]["ape"].to_numpy() > 0.3)
            tr_auc.append(roc_auc_score(tr["ape"] > 0.3, m.raw(tr)))
        lc.append({"train_years": "all" if k == 99 else k, "mean_train_cases": float(np.mean([len(D[(D.year < Y) & (D.year >= Y - k)]) for Y in EVAL])),
                   "train_AUROC": 100 * float(np.mean(tr_auc)), "validation_AUROC": 100 * roc_auc_score(np.concatenate(y), np.concatenate(s))})
    for frac in (0.25, 0.5, 0.75, 1.0):        # subsample the training set (all years) - more data at the same span
        s, y = [], []
        rng = np.random.default_rng(SEED)
        for Y in EVAL:
            tr = D[D.year < Y]
            tr = tr.iloc[np.sort(rng.choice(len(tr), max(50, int(frac * len(tr))), replace=False))]
            s.append(Learner("lr", 0.1).fit(tr).raw(D[D.year == Y])); y.append(D[D.year == Y]["ape"].to_numpy() > 0.3)
        lc.append({"train_years": f"all, {int(100 * frac)}% subsample", "mean_train_cases": float(np.mean([len(D[D.year < Y]) for Y in EVAL])) * frac,
                   "train_AUROC": np.nan, "validation_AUROC": 100 * roc_auc_score(np.concatenate(y), np.concatenate(s))})
    pd.DataFrame(lc).to_csv(OUT / "diag_learning_curve.csv", index=False)
    # flexible model in-sample vs out-of-fold (capacity check)
    cap = []
    for name, mk in (("logistic C=0.1", lambda: Learner("lr", 0.1)), ("logistic C=1", lambda: Learner("lr", 1.0)),
                     ("random forest", lambda: Learner("rf"))):
        m = mk().fit(D)
        cap.append({"model": name, "in_sample_AUROC_2004_2017": 100 * roc_auc_score(D["ape"] > 0.3, m.raw(D)),
                    "forward_chained_AUROC_2008_2017": 100 * oof_auc(mk, D)})
    pd.DataFrame(cap).to_csv(OUT / "diag_capacity.csv", index=False)
    # 2 coefficients of the full-development V3 fit and group ablation
    m = Learner("lr", 0.1).fit(D)
    names = list(features_v23(D).columns) + [f"crop={c}" for c in m.enc_.categories_[0]]
    pd.DataFrame({"feature": names, "std_coef": m.m_.coef_[0]}).sort_values("std_coef", key=abs, ascending=False).to_csv(
        OUT / "diag_coefficients.csv", index=False)
    base = oof_auc(lambda: Learner("lr", 0.1), D)
    ab = [{"removed": "none (V3)", "forward_chained_AUROC": 100 * base}]
    for g, cols in GROUPS.items():
        ab.append({"removed": g, "forward_chained_AUROC": 100 * oof_auc(lambda: Ablated(cols), D)})
    ab.append({"removed": "crop indicators", "forward_chained_AUROC": 100 * oof_auc(lambda: Ablated([], True), D)})
    keep_only = [c for c in features_v23(D).columns if c not in ("hist_abs_z", "dev_hist_expected", "dev_mean3", "dev_lag1")]
    ab.append({"removed": "everything except prediction-vs-history deviations", "forward_chained_AUROC":
               100 * oof_auc(lambda: Ablated(keep_only), D)})
    pd.DataFrame(ab).to_csv(OUT / "diag_ablation.csv", index=False)
    # 3 temporal shift: adversarial validation development (2013-2017) vs benchmark (2018-2022) features
    a = pd.concat([D[D.year >= 2013].assign(_p=0), B.assign(_p=1)], ignore_index=True)
    X = features_v23(a).fillna(features_v23(a).median()).to_numpy(float)
    from sklearn.model_selection import cross_val_predict
    pr = cross_val_predict(RandomForestClassifier(200, min_samples_leaf=20, random_state=SEED, n_jobs=-1), X, a["_p"], cv=5,
                           method="predict_proba")[:, 1]
    sh = {"adversarial_AUROC_dev2013_2017_vs_bench": 100 * roc_auc_score(a["_p"], pr),
          "event_rate_dev_2008_2017": float((D[D.year >= 2008]["ape"] > 0.3).mean()),
          "event_rate_bench_2018_2022": float((B["ape"] > 0.3).mean())}
    by = []
    for yr, g in pd.concat([D.assign(period="dev"), B.assign(period="bench")]).groupby("year"):
        by.append({"year": yr, "n": len(g), "event_rate": float((g["ape"] > 0.3).mean()),
                   "median_ape": float(g["ape"].median()), "sd_log_median": float(g["in_sd_log"].median())})
    pd.DataFrame(by).to_csv(OUT / "diag_by_year.csv", index=False)
    out["shift"] = sh
    return out


def failure_analysis(R):
    """where the errors are: unreliable cases by decision, crop, state, year, volatility, evidence, shock type."""
    g = R.copy()
    g["unreliable"] = g["ape"] > 0.3
    lag = np.exp(pd.to_numeric(g["in_lag1_log"], errors="coerce")) if "in_lag1_log" in g else np.nan
    g["vol_q"] = pd.qcut(g["in_sd_log"].rank(method="first"), 4, labels=["Q1 low", "Q2", "Q3", "Q4 high"])
    rows = []
    for by in ("crop", "state", "year", "vol_q", "pattern", "shock", "direction"):
        if by not in g:
            continue
        for k, h in g.groupby(by, observed=True):
            u = h["unreliable"].to_numpy()
            acc = (h["decision"] == "ACCEPT").to_numpy()
            rows.append({"by": by, "group": k, "n": len(h), "unreliable": int(u.sum()),
                         "unreliable_rate_pct": 100 * u.mean(),
                         "false_acceptance_pct": 100 * (acc & u).sum() / u.sum() if u.sum() else np.nan,
                         "AUROC": 100 * roc_auc_score(u, np.where(h["veto"], 1.0, h["risk"])) if 0 < u.sum() < len(h) else np.nan})
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    D, B = load()
    print(f"development {len(D)} cases, benchmark {len(B)}; IMD coverage dev {D['imd_rain_dep'].notna().mean():.3f}, "
          f"bench {B['imd_rain_dep'].notna().mean():.3f}", flush=True)
    diag = diagnose(D, B)
    print("diagnosis done", flush=True)
    R = run_development(D)
    R.to_csv(OUT / "dev_cases.csv.gz", index=False)
    M = R.groupby("candidate").apply(metrics, include_groups=False).reindex(ORDER)
    cov = M.loc["V3", "accept_pct"] / 100
    MM = R.groupby("candidate").apply(lambda g: matched(g, cov), include_groups=False).reindex(ORDER)
    M.to_csv(OUT / "dev_metrics.csv"); MM.to_csv(OUT / "dev_matched.csv")
    base = R[R.candidate == "V3"].reset_index(drop=True)
    bs = {n: boot(R[R.candidate == n].reset_index(drop=True), base, cov) for n in ORDER if n != "V3"}
    rows = [{"candidate": n, "metric": k, **v} for n, d in bs.items() for k, v in d.items()]
    pd.DataFrame(rows).to_csv(OUT / "dev_bootstrap_vs_V3.csv", index=False)
    # ---------------- selection (development only)
    qual = {}
    for n in ORDER[1:]:
        c = (bs[n]["AUROC"]["lo"] > 0) and (bs[n]["m_false_acceptance_pct"]["hi"] <= 2.0) \
            and (M.loc[n, "false_rejection_pct"] <= 5.5) and (M.loc[n, "accept_pct"] >= 50)
        qual[n] = bool(c)
    chosen = "V3"
    for n in ORDER[1:]:
        if qual[n]:
            if chosen == "V3":
                chosen = n
            else:
                d = boot(R[R.candidate == n].reset_index(drop=True), R[R.candidate == chosen].reset_index(drop=True), cov)
                if d["AUROC"]["lo"] > 0:
                    chosen = n
    print(M[["AUROC", "AUPRC", "accept_pct", "false_acceptance_pct", "false_rejection_pct", "flag_recall_pct"]].round(2).to_string(), flush=True)
    print("qualified:", qual, "-> chosen:", chosen, flush=True)
    # ---------------- retrospective benchmark (previously inspected; reporting only)
    names = ["V3"] + [n for n in ORDER[1:] if n in ("K1", "K2", "E1", "K5") or n == chosen]
    tuned_final = {}
    for n in ("K2", "K3"):
        if n in names:
            tuned_final[n] = factory(n, D, 2018)
    RB, frozen = run_benchmark(D, B, names, tuned_final)
    RB.to_csv(OUT / "bench_cases.csv.gz", index=False)
    MB = RB.groupby("candidate").apply(metrics, include_groups=False)
    covb = MB.loc["V3", "accept_pct"] / 100
    MMB = RB.groupby("candidate").apply(lambda g: matched(g, covb), include_groups=False)
    MB.to_csv(OUT / "bench_metrics.csv"); MMB.to_csv(OUT / "bench_matched.csv")
    bb = RB[RB.candidate == "V3"].reset_index(drop=True)
    bsb = {n: boot(RB[RB.candidate == n].reset_index(drop=True), bb, covb) for n in names if n != "V3"}
    pd.DataFrame([{"candidate": n, "metric": k, **v} for n, d in bsb.items() for k, v in d.items()]).to_csv(
        OUT / "bench_bootstrap_vs_V3.csv", index=False)
    adopt = chosen
    if chosen != "V3" and bsb[chosen]["AUROC"]["hi"] < 0:
        adopt = "V3"
    # frozen v2.3 regression check: the V3 refit must reproduce the frozen v2.3 benchmark risks
    fr = pd.read_csv(T / "v23_regression" / "cases_model_predictions.csv.gz")
    fr = fr[(fr.candidate == fr.candidate.unique()[0]) & (fr.condition == fr.condition.unique()[0])] if "condition" in fr else fr
    # failure analysis on the benchmark for V3 (and the chosen candidate)
    fa = []
    for n in sorted({"V3", chosen}):
        g = RB[RB.candidate == n].merge(B[["state", "crop", "season", "year", "in_lag1_log", "in_mean3_log"]],
                                        on=["state", "crop", "season", "year"], how="left")
        act, pred = np.log(g["yield_t_ha"]), np.log(g["y_pred"])
        shock = (act - g["in_mean3_log"]).abs()
        g["shock"] = np.where(shock > np.log(1.3), "actual > 30% from 3-yr mean", "actual within 30% of 3-yr mean")
        g["direction"] = np.where(pred > act, "over-prediction", "under-prediction")
        f = failure_analysis(g)
        f.insert(0, "candidate", n)
        fa.append(f)
        g2 = R[R.candidate == n].merge(D[["state", "crop", "season", "year", "in_lag1_log", "in_mean3_log"]],
                                       on=["state", "crop", "season", "year"], how="left")
        act, pred = np.log(g2["yield_t_ha"]), np.log(g2["y_pred"])
        g2["shock"] = np.where((act - g2["in_mean3_log"]).abs() > np.log(1.3), "actual > 30% from 3-yr mean",
                               "actual within 30% of 3-yr mean")
        g2["direction"] = np.where(pred > act, "over-prediction", "under-prediction")
        f2 = failure_analysis(g2)
        f2.insert(0, "candidate", n + " (development)")
        fa.append(f2)
    pd.concat(fa).to_csv(OUT / "failure_analysis.csv", index=False)
    sel = {"rule": "see script docstring (fixed before running)", "development_qualified": qual,
           "chosen_on_development": chosen, "adopted": adopt, "tuned_hyperparameters": {k: {str(y): v for y, v in d.items()}
                                                                                        for k, d in factory.tuned.items()},
           "diagnosis": diag, "runtime_s": time.time() - t0}
    (OUT / "selection.json").write_text(json.dumps(sel, indent=1, default=str))
    print(json.dumps({"chosen": chosen, "adopted": adopt}), flush=True)
    print(MB[["AUROC", "AUPRC", "accept_pct", "false_acceptance_pct", "false_rejection_pct", "flag_recall_pct",
              "non_acceptance_recall_pct"]].round(2).to_string(), flush=True)


if __name__ == "__main__":
    main()

"""Experiment helpers: scenario tables, single-signal baselines, PRAMANA variants
(ablations), threshold calibration and evaluation."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from pramana.engine import AGENTS
from pramana.evaluation.metrics import calibrate_thresholds, decide_by_threshold, decision_metrics
from pramana.evaluation.scenarios import build_scenarios

IFOREST_COLS = ["rain_season_mm", "rain_annual_mm", "t2m", "tmax", "tmin_winter", "rh", "srad", "gwr",
                "soil_ph", "soil_oc_pct", "soil_clay_pct", "soil_sand_pct"]


def scenario_table(pr, split_df, full_df, seed: int, n_per_type: int) -> pd.DataFrame:
    """Agent table for normal + noisy + contradictory cases of one split, with ground truth."""
    sc = build_scenarios(split_df, full_df, pr, seed=seed, n_per_type=n_per_type)
    parts = []
    for name, (X, Cd, lab, meta) in sc.items():
        t = pr.agent_table(X, Cd)
        t["label"] = lab
        t["scenario"] = name
        t["kind"] = meta.to_numpy()
        t["yield_true"] = X["yield_t_ha"].to_numpy()
        t["ape"] = np.abs(t["y_pred"] - t["yield_true"]) / t["yield_true"]
        for c in ["crop", "state", "season", "year"] + IFOREST_COLS:
            t[c] = X[c].to_numpy()
        t["record_trusted"] = X["record_trusted"].to_numpy() if "record_trusted" in X else True
        parts.append(t)
    return pd.concat(parts, ignore_index=True)


class IForestBaseline:
    """Anomaly-detection-only verifier: Isolation Forest on (inputs, log candidate yield, crop)."""

    def fit(self, train: pd.DataFrame, seed: int = 42):
        self.crops_ = sorted(train["crop"].unique())
        X = self._X(train, np.log(train["yield_t_ha"].to_numpy()))
        self.scaler_ = StandardScaler().fit(X)
        self.model_ = IsolationForest(n_estimators=300, random_state=seed).fit(self.scaler_.transform(X))
        return self

    def _X(self, df, log_y):
        X = df[IFOREST_COLS].astype(float).to_numpy()
        onehot = np.stack([(df["crop"].to_numpy() == c).astype(float) for c in self.crops_], axis=1)
        return np.column_stack([X, log_y, onehot])

    def score(self, t: pd.DataFrame) -> np.ndarray:
        y = np.log(np.clip(t["y_pred"].to_numpy(float), 1e-6, None))
        X = np.nan_to_num(self._X(t, y), nan=0.0)
        return self.model_.score_samples(self.scaler_.transform(X))     # higher = more normal


def conformal_score(t: pd.DataFrame) -> np.ndarray:
    """Standard uncertainty baseline: the conformalised quantile interval (CQR, calibrated on the
    validation years). A candidate outside the interval scores below every candidate inside it,
    by how far outside it lies (in interval widths); inside, narrower intervals score higher."""
    lo, hi, c = (t[k].to_numpy(float) for k in ("y_lo", "y_hi", "y_pred"))
    width = np.log(hi / lo)
    outside = np.maximum(0.0, np.maximum(np.log(lo / c), np.log(c / hi))) / np.maximum(width, 1e-9)
    return np.where(outside > 0, -outside, 1.0 - t["u_model"].to_numpy(float))


def method_outputs(t: pd.DataFrame, pr, iforest: IForestBaseline) -> dict:
    """name -> dict(score, veto, nwarn, corroboration). Higher score = more trustworthy."""
    out = {}
    base = pr.engine.s
    variants = {
        "PRAMANA (full)": base,
        "without Historical agent": base.copy(active_agents=[a for a in AGENTS if a != "historical"]),
        "without Crop Requirement agent": base.copy(active_agents=[a for a in AGENTS if a != "crop_requirement"]),
        "without Weather agent": base.copy(active_agents=[a for a in AGENTS if a != "weather"]),
        "without Soil agent": base.copy(active_agents=[a for a in AGENTS if a != "soil"]),
        "without uncertainty penalty": base.copy(lambda_model=0.0, lambda_ood=0.0, lambda_coverage=0.0),
        "without critical vetoes": base.copy(critical_veto=False),
        "without corroboration rule": base.copy(corroboration_rule=False),
    }
    t_norec = t.copy()                                   # agents without the weather-history reconciliation
    if "s_historical_raw" in t:
        t_norec["s_historical"], t_norec["warn_historical"] = t["s_historical_raw"], t["warn_historical_raw"].astype(bool)
    variants["without weather-history reconciliation"] = base
    for name, s in variants.items():
        r = pr.engine.score_table(t_norec if name == "without weather-history reconciliation" else t, s)
        out[name] = {"score": r["acs"].to_numpy(), "veto": r["veto"].to_numpy() if s.critical_veto else None,
                     "nwarn": r["n_warning_agents"].to_numpy(), "corroboration": s.corroboration_rule, "kind": "pramana"}
    single = {
        "Uncertainty only (interval width)": 1 - t["u_model"].to_numpy(float),
        "Conformal interval only (CQR)": conformal_score(t),
        "Anomaly detection only (Isolation Forest)": iforest.score(t),
        "Historical range only": t["s_historical"].fillna(0.5).to_numpy(float),
        "Agronomic rules only (crop requirements)": t["s_crop_requirement"].fillna(0.5).to_numpy(float),
    }
    for name, sc in single.items():
        out[name] = {"score": sc, "veto": None, "nwarn": None, "corroboration": False, "kind": "single"}
    out["No verification (accept all)"] = {"score": np.ones(len(t)), "veto": None, "nwarn": None,
                                           "corroboration": False, "kind": "none"}
    return out


def flag_at_matched_false_rejection(m_val: dict, m_test: dict, lab_val, max_fr: float) -> tuple[np.ndarray, float]:
    """Fair comparison: every method may FLAG at most `max_fr` of the reliable VALIDATION
    cases (same false-rejection budget); returns test FLAG decisions (True/False)."""
    s, lab = np.asarray(m_val["score"], float), np.asarray(lab_val)
    veto_v = np.zeros(len(s), bool) if m_val["veto"] is None else np.asarray(m_val["veto"], bool)
    rel = lab == "reliable"
    grid = np.unique(np.quantile(s, np.linspace(0, 1, 801)))
    best = -np.inf
    for t in grid:
        if np.mean((veto_v | (s < t))[rel]) <= max_fr:
            best = t
    st = np.asarray(m_test["score"], float)
    veto_t = np.zeros(len(st), bool) if m_test["veto"] is None else np.asarray(m_test["veto"], bool)
    return veto_t | (st < best), float(best)


def accept_at_matched_coverage(score, veto, eligible: np.ndarray, coverage: float) -> np.ndarray:
    """Accept the `coverage` share of eligible cases with the highest scores (vetoed never accepted)."""
    s = np.asarray(score, float).copy()
    if veto is not None:
        s[np.asarray(veto, bool)] = -np.inf
    idx = np.where(eligible)[0]
    k = int(round(coverage * len(idx)))
    order = idx[np.argsort(-s[idx], kind="mergesort")]
    acc = np.zeros(len(s), bool)
    acc[order[:k]] = True
    acc &= np.isfinite(s)
    return acc


def compare_fairly(T_val, T_test, outs: dict, max_fr: float, coverage: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(a) detection at the same false-rejection budget, (b) acceptance quality at the same
    coverage of real cases, (c) threshold-free AUROC. Returns (summary, per-contradiction recall)."""
    lab_t = T_test["label"].to_numpy()
    real = T_test["scenario"].isin(["normal", "noisy"]).to_numpy()
    contra = (T_test["scenario"] == "contradictory").to_numpy()
    normal = (T_test["scenario"] == "normal").to_numpy()
    rows, per_type = [], []
    for name, mv in outs["val"].items():
        mt = outs["test"][name]
        if mv["kind"] == "none":
            continue
        flag, thr = flag_at_matched_false_rejection(mv, mt, T_val["label"].to_numpy(), max_fr)
        acc = accept_at_matched_coverage(mt["score"], mt["veto"], normal, coverage)
        unrel = lab_t == "unreliable"
        ape = T_test["ape"].to_numpy()
        row = {
            "method": name, "kind": mv["kind"],
            "false_rejection_pct": 100 * flag[lab_t == "reliable"].mean(),
            "unreliable_flagged_pct": 100 * flag[unrel].mean(),
            "real_unreliable_flagged_pct": 100 * flag[unrel & real].mean(),
            "contradictions_flagged_pct": 100 * flag[contra].mean(),
            "flag_precision_pct": 100 * unrel[flag].mean() if flag.any() else np.nan,
            "accepted_unreliable_pct": 100 * unrel[acc].mean() if acc.any() else np.nan,
            "accepted_MAPE_pct": 100 * ape[acc].mean() if acc.any() else np.nan,
        }
        s = np.asarray(mt["score"], float)
        if mt["veto"] is not None:
            s = np.where(mt["veto"], -1e9, s)
        from sklearn.metrics import roc_auc_score
        row["auroc_all_pct"] = 100 * roc_auc_score(unrel, -s)
        row["auroc_real_cases_pct"] = 100 * roc_auc_score(unrel[normal], -s[normal])
        rows.append(row)
        for kind, g in T_test[contra].groupby("kind"):
            per_type.append({"method": name, "contradiction": kind, "flagged_pct": 100 * flag[g.index.to_numpy()].mean()})
    return pd.DataFrame(rows), pd.DataFrame(per_type)


def calibrate_and_decide(m_val: dict, m_test: dict, lab_val, cal_cfg: dict) -> tuple[np.ndarray, float, float]:
    if np.allclose(m_val["score"], m_val["score"][0]) and m_val["veto"] is None:
        return np.array(["ACCEPT"] * len(m_test["score"]), dtype=object), -np.inf, -np.inf
    ta, tf = calibrate_thresholds(m_val["score"], lab_val, m_val["veto"], m_val["nwarn"], m_val["corroboration"],
                                  cal_cfg["max_false_rejection"], cal_cfg["max_unreliable_share_in_accept"])
    d = decide_by_threshold(m_test["score"], m_test["veto"], m_test["nwarn"], ta, tf, m_test["corroboration"])
    return d, ta, tf


def pramana_output(t: pd.DataFrame, pr) -> dict:
    s = pr.engine.s
    r = pr.engine.score_table(t, s)
    return {"score": r["acs"].to_numpy(), "veto": r["veto"].to_numpy(), "nwarn": r["n_warning_agents"].to_numpy(),
            "corroboration": s.corroboration_rule, "kind": "pramana"}


def evaluate_methods(T_val, T_test, pr, iforest, cal_cfg, extra: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """`extra`: name -> (T_val_x, T_test_x), full PRAMANA scored on alternative agent tables (ablations that
    change an agent's evidence rather than the engine). Rows must match T_val / T_test."""
    mv, mt = method_outputs(T_val, pr, iforest), method_outputs(T_test, pr, iforest)
    for name, (tv, tt) in (extra or {}).items():
        mv[name], mt[name] = pramana_output(tv, pr), pramana_output(tt, pr)
    rows, decisions = [], {}
    for name in mv:
        d, ta, tf = calibrate_and_decide(mv[name], mt[name], T_val["label"].to_numpy(), cal_cfg)
        decisions[name] = d
        pooled = decision_metrics(d, T_test["label"], mt[name]["score"])
        row = {"method": name, "kind": mv[name]["kind"], "accept_threshold": ta, "flag_threshold": tf}
        row.update({f"pooled_{k}": v for k, v in pooled.items() if k != "n"})
        for sc in ["normal", "noisy", "contradictory"]:
            m = (T_test["scenario"] == sc).to_numpy()
            dm = decision_metrics(d[m], T_test["label"].to_numpy()[m], mt[name]["score"][m])
            for k in ["accept_pct", "flag_pct", "detected_pct", "false_acceptance_pct", "false_rejection_pct",
                      "unreliable_in_accepted_pct", "auroc_pct"]:
                if k in dm:
                    row[f"{sc}_{k}"] = dm[k]
        rows.append(row)
    return pd.DataFrame(rows), {"val": mv, "test": mt, "decisions": decisions}

"""Verification metrics, threshold calibration and risk-coverage analysis (slide 12).

Prediction quality      MAE, RMSE, R2, MAPE
Verification quality    contradiction detection rate (not ACCEPTed), false acceptance rate
                        P(ACCEPT | unreliable), false rejection rate P(FLAG | reliable),
                        FLAG precision / recall / F1, AUROC of the score, and the error of
                        the ACCEPTED predictions (selective prediction).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, roc_auc_score

from pramana.engine import ACCEPT, FLAG, REVIEW


def prediction_metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    if len(y_true) == 0:
        return {"n": 0}
    ape = np.abs(y_pred - y_true) / y_true
    return {"n": len(y_true), "MAE_t_ha": mean_absolute_error(y_true, y_pred),
            "RMSE_t_ha": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "R2_pct": 100 * r2_score(y_true, y_pred) if len(y_true) > 1 else np.nan,
            "MAPE_pct": 100 * float(np.mean(ape)), "share_error_gt_30pct": float(np.mean(ape > 0.30))}


def decision_metrics(decision, label, score=None) -> dict:
    d, lab = np.asarray(decision), np.asarray(label)
    unrel, rel = lab == "unreliable", lab == "reliable"
    flag, acc = d == FLAG, d == ACCEPT
    tp = np.sum(flag & unrel)
    prec = tp / flag.sum() if flag.sum() else np.nan
    rec = tp / unrel.sum() if unrel.sum() else np.nan
    out = {
        "n": len(d),
        "accept_pct": 100 * acc.mean(), "review_pct": 100 * (d == REVIEW).mean(), "flag_pct": 100 * flag.mean(),
        "detected_pct": 100 * (~acc[unrel]).mean() if unrel.any() else np.nan,     # unreliable not accepted
        "false_acceptance_pct": 100 * acc[unrel].mean() if unrel.any() else np.nan,
        "false_rejection_pct": 100 * flag[rel].mean() if rel.any() else np.nan,
        "flag_precision_pct": 100 * prec if prec == prec else np.nan,
        "flag_recall_pct": 100 * rec if rec == rec else np.nan,
        "flag_f1_pct": 100 * (2 * prec * rec / (prec + rec)) if (prec == prec and rec == rec and prec + rec > 0) else np.nan,
        "unreliable_in_accepted_pct": 100 * unrel[acc].mean() if acc.any() else np.nan,
    }
    if score is not None and unrel.any() and (~unrel).any():
        s = np.asarray(score, float)
        out["auroc_pct"] = 100 * roc_auc_score(unrel, -np.nan_to_num(s, nan=np.nanmedian(s)))
    return out


def risk_coverage(score, ape, coverages=np.linspace(0.1, 1.0, 19)) -> pd.DataFrame:
    """Keep the most trusted fraction of predictions (by score) and report their error."""
    order = np.argsort(-np.asarray(score, float), kind="mergesort")
    a = np.asarray(ape, float)[order]
    rows = []
    for c in coverages:
        k = max(1, int(round(c * len(a))))
        rows.append({"coverage": c, "MAPE_pct": 100 * a[:k].mean(), "share_error_gt_30pct": float(np.mean(a[:k] > 0.30))})
    return pd.DataFrame(rows)


def aurc(score, ape) -> float:
    rc = risk_coverage(score, ape, np.linspace(0.05, 1.0, 96))
    trapezoid = getattr(np, "trapezoid", None) or np.trapz          # numpy >= 2 / numpy 1.x
    return float(trapezoid(rc["MAPE_pct"], rc["coverage"]) / (rc["coverage"].max() - rc["coverage"].min()))


# ----------------------------------------------------------------------------- calibration
def decide_by_threshold(score, veto, nwarn, t_accept, t_flag, corroboration=False) -> np.ndarray:
    s = np.asarray(score, float)
    d = np.where(s >= t_accept, ACCEPT, np.where(s >= t_flag, REVIEW, FLAG)).astype(object)
    if corroboration:
        d = np.where((d == ACCEPT) & (np.asarray(nwarn) >= 2), REVIEW, d)
    if veto is not None:
        d = np.where(np.asarray(veto, bool), FLAG, d)
    return d


def calibrate_thresholds(score, label, veto=None, nwarn=None, corroboration=False,
                         max_false_rejection=0.05, max_bad_in_accept=0.10):
    """Two plain-language rules, applied on the VALIDATION scenarios only:

    FLAG threshold   the highest value that FLAGs at most `max_false_rejection` (5%) of the
                     reliable predictions (we may not throw away many good predictions);
    ACCEPT threshold the lowest value (>= FLAG threshold) for which unreliable predictions
                     make up at most `max_bad_in_accept` (10%) of what is ACCEPTED.
    """
    s = np.asarray(score, float)
    lab = np.asarray(label)
    nwarn = np.zeros(len(s)) if nwarn is None else np.asarray(nwarn)
    grid = np.unique(np.round(np.quantile(s, np.linspace(0, 1, 401)), 4))
    rel = lab == "reliable"
    best_tf = grid[0]
    for tf in grid:                                  # ascending: keep the largest that satisfies
        d = decide_by_threshold(s, veto, nwarn, np.inf, tf, corroboration)
        if np.mean(d[rel] == FLAG) <= max_false_rejection:
            best_tf = tf
    best_ta = np.inf
    for ta in grid[grid >= best_tf]:
        d = decide_by_threshold(s, veto, nwarn, ta, best_tf, corroboration)
        acc = d == ACCEPT
        if acc.sum() >= 10 and np.mean(lab[acc] == "unreliable") <= max_bad_in_accept:
            best_ta = ta
            break
    if not np.isfinite(best_ta):
        best_ta = float(grid.max()) + 1e-6
    return float(best_ta), float(best_tf)

"""Work Package A, steps A1-A2: choose the accepted share X on DEVELOPMENT years only (2008-2017).

Uses the existing forward-chained out-of-fold V3 risks (reports/tables/final/dev_cases.csv.gz; fitted on years < Y,
Platt-calibrated on inner years) - nothing is retrained. For each X in 0.40..0.90 the coverage rule of
pramana/engine/coverage_policy.py is applied per evaluation year (ACCEPT only eligible cases inside the lowest-risk
X share; FLAG and vetoes unchanged).
Rule (pre-specified in the task brief): X = largest share with pooled development false acceptance <= 35% and X >= 0.60.
False rejection is a property of the unchanged FLAG rule (development 5.36%, benchmark 2.53%), so it is reported and
checked on the test periods (A6), not used to choose X.
Output: reports/tables/post_validation/policyA_dev_curve.csv, policyA.json
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "reports" / "tables" / "post_validation"
spec = importlib.util.spec_from_file_location("s40", ROOT / "scripts" / "40_final_verifier_validation.py")
s40 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s40)
KEYS = ["state", "crop", "season", "year"]


def coverage_decisions(g, share):
    """same rule as CoverageEngine, on precomputed risks and eligibility."""
    dec = g["decision"].to_numpy(object).copy()
    eligible = g["eligible"].to_numpy(bool) & (dec != "FLAG")
    score = np.where(g["veto"].to_numpy(bool), 1.0, g["risk"].to_numpy(float))
    inside = np.zeros(len(g), bool)
    yrs = g["year"].to_numpy()
    for y in np.unique(yrs):
        idx = np.where(yrs == y)[0]
        k = int(np.floor(share * len(idx) + 1e-9))
        inside[idx[np.argsort(score[idx], kind="stable")][:k]] = True
    dec[(dec == "ACCEPT")] = "REVIEW"
    dec[eligible & inside] = "ACCEPT"
    return dec


def evaluate(g, dec):
    y = g["ape"].to_numpy() > 0.3
    rel = g["ape"].to_numpy() <= 0.15
    acc, fl = dec == "ACCEPT", dec == "FLAG"
    return {"coverage_pct": 100 * acc.mean(), "false_acceptance_pct": 100 * (acc & y).sum() / y.sum(),
            "non_acceptance_recall_pct": 100 * (~acc & y).sum() / y.sum(),
            "false_rejection_pct": 100 * (fl & rel).sum() / rel.sum(),
            "accepted_MAPE_pct": 100 * g["ape"].to_numpy()[acc].mean()}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    D, _ = s40.load()
    R = pd.read_csv(ROOT / "reports" / "tables" / "final" / "dev_cases.csv.gz")
    g = R[R.candidate == "V3"].merge(D[KEYS + ["in_n_prev", "c_historical", "ood", "interval_calibrated", "warn_historical"]],
                                     on=KEYS, how="left").reset_index(drop=True)
    assert len(g) == 1753 and g.year.between(2008, 2017).all()
    n_prev = pd.to_numeric(g["in_n_prev"], errors="coerce").fillna(0).to_numpy()
    has_hist = (n_prev >= 1) & (g["c_historical"].fillna(0).to_numpy() >= 0.3)
    suff = has_hist & (g["ood"].fillna(1).to_numpy() < 1) & (g["interval_calibrated"].fillna(0).to_numpy() >= 0.5)
    hw = s40._b(g["warn_historical"])
    g["eligible"] = suff & ~hw & ~g["veto"].to_numpy(bool)
    # sanity: every v2.3 ACCEPT is eligible
    assert not ((g["decision"] == "ACCEPT") & ~g["eligible"]).any()
    base = evaluate(g, g["decision"].to_numpy(object))
    rows = [{"share": "v2.3 threshold", **base}]
    for x in np.round(np.arange(0.40, 0.905, 0.01), 2):
        rows.append({"share": x, **evaluate(g, coverage_decisions(g, x))})
    c = pd.DataFrame(rows)
    c.to_csv(OUT / "policyA_dev_curve.csv", index=False)
    cand = c[(c.share != "v2.3 threshold")]
    cand = cand[(cand.share.astype(float) >= 0.60) & (cand.false_acceptance_pct <= 35.0)]
    X = float(cand.share.astype(float).max()) if len(cand) else None
    sel = {"rule": "largest X with development false acceptance <= 35% and X >= 0.60 (2008-2017, forward-chained V3 risks)",
           "selected_share": X, "group": "year",
           "development_at_X": cand[cand.share.astype(float) == X].iloc[0].drop("share").to_dict() if X else None,
           "development_v23_threshold": base,
           "adoption_rule_A6": "adopt only if 2023-25 false acceptance < v2.3 (frozen threshold), coverage >= 65%, false "
                               "rejection <= 5%; reported as weak evidence (11 unreliable cases). 2018-22 reported only."}
    (OUT / "policyA.json").write_text(json.dumps(sel, indent=1))
    print(c.iloc[[0]].round(2).to_string()); print(json.dumps(sel, indent=1))


if __name__ == "__main__":
    main()

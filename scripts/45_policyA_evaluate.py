"""Work Package A, steps A5-A6: ONE evaluation of the pre-registered coverage policy (tag policyA-prereg).

Frozen v2.3 engine (models/pramana_v23.joblib) scores the saved agent tables; CoverageEngine re-chooses ACCEPT with the
share fixed in reports/tables/post_validation/policyA.json (chosen on 2008-2017 only). Threshold mode must reproduce
the frozen decisions exactly (checked). Periods: 2018-2022 (previously inspected; reported only) and 2023-24/2024-25
(132 UPAg records; already used once to evaluate v2.3, so this is its second use - weak evidence).
Adoption rule (A6): 2023-25 false acceptance below v2.3, coverage >= 65%, false rejection <= 5%.
Output: reports/tables/post_validation/policyA_results.csv, policyA_decision.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pramana import config as C  # noqa: E402
from pramana.engine.coverage_policy import CoverageEngine, CoveragePolicy  # noqa: E402
from pramana.serialization import load_model  # noqa: E402

OUT = ROOT / "reports" / "tables" / "post_validation"
T = ROOT / "reports" / "tables"


def metrics(ape, dec):
    y, rel = ape > 0.3, ape <= 0.15
    acc, fl = dec == "ACCEPT", dec == "FLAG"
    return {"n": len(ape), "unreliable": int(y.sum()), "coverage_pct": 100 * acc.mean(),
            "false_acceptance_pct": 100 * (acc & y).sum() / y.sum(), "non_acceptance_recall_pct": 100 * (~acc & y).sum() / y.sum(),
            "flag_recall_pct": 100 * (fl & y).sum() / y.sum(), "false_rejection_pct": 100 * (fl & rel).sum() / max(rel.sum(), 1),
            "accepted_MAPE_pct": 100 * ape[acc].mean() if acc.any() else np.nan,
            "unreliable_among_accepted_pct": 100 * y[acc].mean() if acc.any() else np.nan}


def boot(t, da, db, B=2000, seed=45):
    cl = pd.factorize(t["state"].astype(str) + "_" + t["year"].astype(str))[0]
    groups = [np.where(cl == g)[0] for g in range(cl.max() + 1)]
    rng = np.random.default_rng(seed)
    ape = t["ape"].to_numpy()
    keys = ["coverage_pct", "false_acceptance_pct", "non_acceptance_recall_pct", "false_rejection_pct", "accepted_MAPE_pct"]
    acc = {k: [] for k in keys}
    for _ in range(B):
        i = np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])
        if (ape[i] > 0.3).sum() == 0:
            continue
        a, b = metrics(ape[i], da[i]), metrics(ape[i], db[i])
        for k in keys:
            acc[k].append(a[k] - b[k])
    return {k: (float(np.nanquantile(v, 0.025)), float(np.nanquantile(v, 0.975))) for k, v in acc.items()}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    X = json.loads((OUT / "policyA.json").read_text())["selected_share"]
    pr = load_model(C.MODELS_DIR / "pramana_v23.joblib")
    base = CoverageEngine(pr.engine_v23)                                   # threshold mode = v2.3
    cov = CoverageEngine(pr.engine_v23, CoveragePolicy("coverage", X, "year"))
    B = pd.read_csv(T / "v22_final" / "cases_pred.csv.gz", low_memory=False)
    B["ape"] = (B["y_pred"] / B["yield_t_ha"] - 1).abs()
    I = pd.read_csv(T / "final" / "independent_cases_pred.csv.gz", low_memory=False)
    I = I.loc[:, ~I.columns.duplicated()]
    I["ape"] = (I["y_pred"] / I["yield_t_ha"] - 1).abs()
    rows, dec = [], {}
    for name, t in (("benchmark 2018-2022 (inspected; report only)", B), ("independent 2023-25 (second use)", I)):
        d0 = base.score_table(t)["decision"].to_numpy(object)
        d1 = cov.score_table(t)["decision"].to_numpy(object)
        if name.startswith("independent"):
            assert (d0 == I["v23_decision"].to_numpy(object)).all(), "threshold mode must reproduce frozen decisions"
        ape = t["ape"].to_numpy()
        m0, m1 = metrics(ape, d0), metrics(ape, d1)
        ci = boot(t, d1, d0)
        rows.append({"period": name, "policy": "v2.3 threshold (frozen)", **m0})
        rows.append({"period": name, "policy": f"coverage share {X:.2f} per year", **m1,
                     **{f"diff_{k}_CI95": f"{m1[k] - m0[k]:+.2f} ({a:+.2f}, {b:+.2f})" for k, (a, b) in ci.items()}})
        dec[name] = (m0, m1)
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "policyA_results.csv", index=False)
    m0, m1 = dec["independent 2023-25 (second use)"]
    ok = (m1["false_acceptance_pct"] < m0["false_acceptance_pct"]) and m1["coverage_pct"] >= 65 and m1["false_rejection_pct"] <= 5
    out = {"share": X, "adopted": bool(ok), "criteria": {"FA_lower": bool(m1["false_acceptance_pct"] < m0["false_acceptance_pct"]),
           "coverage_ge_65": bool(m1["coverage_pct"] >= 65), "FR_le_5": bool(m1["false_rejection_pct"] <= 5)},
           "evidence_strength": "weak: 11 unreliable cases in 2023-25, second use of that period"}
    (OUT / "policyA_decision.json").write_text(json.dumps(out, indent=1))
    print(r.round(2).T.to_string()); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

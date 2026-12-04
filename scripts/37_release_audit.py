"""Final research release audit: recompute every quoted v2.3 figure from case-level files and check integrity.
Output: reports/tables/release/audit_checks.csv and audit_values.json (nothing is fitted or tuned here)."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pramana.serialization import load_model  # noqa: E402

T = ROOT / "reports" / "tables"
OUT = T / "release"
QUOTED = {"R2_pct": 96.5866, "MAPE_pct": 11.2778, "MAE_t_ha": 0.508781, "RMSE_t_ha": 1.188399,
          "AUROC_pct": 73.4617, "AUPRC_pct": 24.0276, "false_acceptance_pct": 52.0, "false_rejection_pct": 2.5349,
          "flag_recall_pct": 10.6667, "non_acceptance_recall_pct": 48.0, "acceptance_coverage_pct": 79.7059,
          "accepted_MAPE_pct": 8.9895, "unreliable_among_accepted_pct": 4.80,
          "entry_errors_accepted_pct": 0.2188, "entry_errors_flagged_pct": 88.2932, "genuine_flagged_pct": 2.6471}
rows, vals = [], {}


def check(name, ok, value, expected=""):
    rows.append({"check": name, "result": "PASS" if ok else "FAIL", "value": value, "expected": expected})
    print(("PASS " if ok else "FAIL ") + name, "|", value)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    P = pd.read_csv(T / "v22_final" / "cases_pred.csv.gz", low_memory=False)
    y, p = P["yield_t_ha"].to_numpy(), P["y_pred"].to_numpy()
    vals["R2_pct"] = 100 * (1 - np.sum((p - y) ** 2) / np.sum((y - y.mean()) ** 2))
    vals["MAPE_pct"] = 100 * np.mean(np.abs(p / y - 1))
    vals["MAE_t_ha"] = float(np.mean(np.abs(p - y)))
    vals["RMSE_t_ha"] = float(np.sqrt(np.mean((p - y) ** 2)))
    pr = load_model(ROOT / "models" / "pramana_v23.joblib")
    sc = pr.engine_v23.score_table(P)
    ape = np.abs(p / y - 1)
    bad, rel = ape > 0.3, ape <= 0.15
    d = sc["decision"].to_numpy()
    acc, fl = d == "ACCEPT", d == "FLAG"
    score = np.where(sc["veto"].to_numpy(), 1.0, sc["risk"].to_numpy())
    vals.update({"AUROC_pct": 100 * roc_auc_score(bad, score), "AUPRC_pct": 100 * average_precision_score(bad, score),
                 "false_acceptance_pct": 100 * (acc & bad).sum() / bad.sum(), "false_rejection_pct": 100 * (fl & rel).sum() / rel.sum(),
                 "flag_recall_pct": 100 * (fl & bad).sum() / bad.sum(), "non_acceptance_recall_pct": 100 * (~acc & bad).sum() / bad.sum(),
                 "acceptance_coverage_pct": 100 * acc.mean(), "accepted_MAPE_pct": 100 * ape[acc].mean(),
                 "unreliable_among_accepted_pct": 100 * bad[acc].mean()})
    E = pd.read_csv(T / "v22_final" / "cases_errors.csv.gz", low_memory=False)
    G = pd.read_csv(T / "v22_final" / "cases_claims.csv.gz", low_memory=False)
    de, dg = pr.engine_v23.score_table(E)["decision"], pr.engine_v23.score_table(G)["decision"]
    vals.update({"entry_errors_accepted_pct": 100 * (de == "ACCEPT").mean(), "entry_errors_flagged_pct": 100 * (de == "FLAG").mean(),
                 "genuine_flagged_pct": 100 * (dg == "FLAG").mean()})
    for k, q in QUOTED.items():
        tol = 0.01 if k == "unreliable_among_accepted_pct" else (5e-6 if k.endswith("t_ha") else 5e-4)
        check(f"{k} recomputed (quoted {q})", abs(vals[k] - q) <= tol, round(float(vals[k]), 6), q)
    # frozen v2.3 benchmark file agrees with the current engine
    R = pd.read_csv(T / "v23_regression" / "cases_model_predictions.csv.gz")
    check("current engine decisions = frozen benchmark decisions",
          bool((R[R.candidate == "v2.3 (frozen engine)"]["decision"].to_numpy() == d).all()), "1,020 cases")
    check("claim decisions identical to v2.2 (genuine + entry errors)",
          bool((de.to_numpy() == E["v22_decision"].to_numpy()).all() and (dg.to_numpy() == G["v22_decision"].to_numpy()).all()), "1,934 cases")
    # predictor and configuration unchanged
    pr22 = load_model(ROOT / "models" / "pramana_v22.joblib")
    dev = pd.read_csv(ROOT / "data/processed/panel_v22_dev_1997_2017.csv.gz").query("year >= 2012")
    a, b = pr22.candidates(dev), pr.candidates(dev)
    check("predictor outputs identical v2.2 vs v2.3", np.array_equal(a[["y_pred", "y_lo", "y_hi"]].to_numpy(), b[["y_pred", "y_lo", "y_hi"]].to_numpy()), len(dev))
    fz = json.loads((ROOT / "FREEZE_v23.json").read_text())["sha256"]
    for f in ("models/pramana_v23.joblib", "models/engine_v23.yaml", "models/pramana_v22.joblib", "models/engine_v22.yaml"):
        check(f"{f} unchanged since FREEZE_v23", hashlib.sha256((ROOT / f).read_bytes()).hexdigest() == fz[f], f)
    s = pr.engine_v23.s
    check("thresholds unchanged", abs(s.tau_accept - 0.1917783434973717) < 1e-15 and abs(s.tau_flag - 0.26859364580422784) < 1e-15,
          f"tau_accept {s.tau_accept}, tau_flag {s.tau_flag}")
    check("Platt parameters unchanged", abs(pr.engine_v23.risk_model.calibrator_.coef_[0, 0] - 0.6673419616038084) < 1e-12, "a = 0.6673, b = -0.4452")
    tags = subprocess.run(["git", "tag"], cwd=ROOT, capture_output=True, text=True).stdout.split()
    check("historical tags preserved", {"v1-2026-11-28", "v2.1", "v2.2-freeze", "v2.2-final-test", "v2.3-freeze", "v2.3-freeze-2"} <= set(tags), tags)
    check("both v2.3 freeze records preserved", (T / "v23_regression" / "FREEZE_v23_first_attempt.json").exists()
          and (T / "v23_regression" / "first_freeze_run").exists() and "amendment" in json.loads((ROOT / "FREEZE_v23.json").read_text()), "first attempt + amended")
    check("development data never include 2018+", int(dev["year"].max()) <= 2017 and int(pd.read_csv(T / "v22" / "oof_cases.csv.gz", usecols=["year"])["year"].max()) <= 2017, "max year 2017")
    # unsupported patterns
    sup = sc["risk_is_calibrated_probability"].to_numpy()
    vals["supported_n"], vals["unsupported_n"], vals["unsupported_accepted"] = int(sup.sum()), int((~sup).sum()), int((acc & ~sup).sum())
    vals["unsupported_unreliable"] = int((bad & ~sup).sum())
    vals["unsupported_accepted_unreliable"] = int((acc & ~sup & bad).sum())
    vals["supported_accepted_unreliable_rate_pct"] = 100 * bad[acc & sup].mean()
    vals["unsupported_accepted_unreliable_rate_pct"] = 100 * bad[acc & ~sup].mean() if (acc & ~sup).any() else None
    check("unsupported-pattern counts (917 / 103 / 23 accepted)", (vals["supported_n"], vals["unsupported_n"], vals["unsupported_accepted"]) == (917, 103, 23),
          (vals["supported_n"], vals["unsupported_n"], vals["unsupported_accepted"]))
    check("claim risk never labelled a calibrated probability",
          not pr.engine_v23.score_table(G)["risk_is_calibrated_probability"].any(), "genuine claims")
    pd.DataFrame(rows).to_csv(OUT / "audit_checks.csv", index=False)
    (OUT / "audit_values.json").write_text(json.dumps({k: (float(v) if v is not None else None) for k, v in vals.items()}, indent=1))
    print(sum(r["result"] == "PASS" for r in rows), "of", len(rows), "checks pass")


if __name__ == "__main__":
    main()

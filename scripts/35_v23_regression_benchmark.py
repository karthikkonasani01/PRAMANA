"""v2.3 - PREVIOUSLY SEEN regression benchmark on 2018-2022 (the v2.2 final test). Run after FREEZE_v23.json.

Uses the saved v2.2 case files (identical M6-H predictions, intervals and agent evidence for every method):
reports/tables/v22_final/cases_{pred,claims,errors,nohist}.csv.gz. Nothing is refitted on 2018-2022.
Methods on model predictions:
  V0 v2.2 as recorded | V1-V5 deployment versions (fitted on 2004-2017, Platt + thresholds from forward-chained
  2014-2017, exactly as scripts/34) | V6 = V3 + abstention for unsupported patterns | v2.3 = the frozen engine (V3)
Outputs: reports/tables/v23_regression/*.csv(.gz)
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from pramana.engine.v23 import availability_pattern  # noqa: E402
from pramana.serialization import load_model  # noqa: E402

cand = __import__("31_v23_verifier_candidates")
T = ROOT / "reports" / "tables"
OUT = T / "v23_regression"


def verify_freeze():
    fz = json.loads((ROOT / "FREEZE_v23.json").read_text())
    bad = [f for f, h in fz["sha256"].items() if hashlib.sha256((ROOT / f).read_bytes()).hexdigest() != h]
    if bad:
        sys.exit("v2.3 frozen files changed - refused: " + ", ".join(bad))


def deploy(name, D):
    inner = []
    for t in range(2014, 2018):
        m_t = cand.fit_model(name, D[D.year < t])
        x = D[D.year == t].copy()
        x["raw"] = m_t.raw_risk(x)
        inner.append(x)
    I = pd.concat(inner, ignore_index=True)
    m = cand.fit_model(name, D)
    cal = LogisticRegression(C=1e6).fit(cand.logit(I["raw"].to_numpy())[:, None], (I["ape"] > 0.3).astype(int))
    ta, tf = cand.thresholds(cal.predict_proba(cand.logit(I["raw"].to_numpy())[:, None])[:, 1], I)
    cnt = pd.DataFrame({"p": availability_pattern(I), "y": I["ape"] > 0.3}).groupby("p")["y"].agg(["size", "sum"])
    sup = cnt[(cnt["size"] >= cand.MIN_PATTERN_N) & (cnt["sum"] >= cand.MIN_PATTERN_POS)].index.tolist()
    return m, cal, ta, tf, sup


def main():
    verify_freeze()
    OUT.mkdir(parents=True, exist_ok=True)
    D = pd.read_csv(T / "v22" / "oof_cases.csv.gz", low_memory=False)
    D["y_model"] = np.sqrt(D["y_lo"] * D["y_hi"])
    F = {k: pd.read_csv(T / "v22_final" / f"cases_{k}.csv.gz", low_memory=False) for k in ("pred", "claims", "errors", "nohist")}
    for k, t in F.items():
        t["ape"] = (t["y_pred"] / t["yield_t_ha"] - 1).abs()
    P = F["pred"]
    pr = load_model(ROOT / "models" / "pramana_v23.joblib")
    rows = []
    v0 = cand.pack(P, "V0 v2.2 (recorded)", "2018-2022", P["v22_risk"].to_numpy(), P["v22_decision"].to_numpy(), 0,
                   pr.engine_v22.s.tau_accept, pr.engine_v22.s.tau_flag)
    rows.append(v0)
    for n in ("V1", "V2", "V3", "V4", "V5"):
        m, cal, ta, tf, sup = deploy(n, D)
        r = cal.predict_proba(cand.logit(m.raw_risk(P))[:, None])[:, 1]
        rows.append(cand.pack(P, n, "2018-2022", r, cand.decide(r, P, ta, tf), 0, ta, tf, m.raw_risk(P)))
        if n == "V3":
            s = np.isin(availability_pattern(P).to_numpy(), sup)
            rows.append(cand.pack(P, "V6 (V3 + pattern abstention)", "2018-2022", r, cand.decide(r, P, ta, tf, s), 0, ta, tf))
    t0 = time.time()
    sc = pr.engine_v23.score_table(P)
    per_case_ms = 1000 * (time.time() - t0) / len(P)
    rows.append(cand.pack(P, "v2.3 (frozen engine)", "2018-2022", sc["risk"].to_numpy(), sc["decision"].to_numpy(), 0,
                          pr.engine_v23.s.tau_accept, pr.engine_v23.s.tau_flag, pr.engine_v23.risk_model.raw_risk(P)))
    R = pd.concat(rows, ignore_index=True)
    R["evidence_pattern"] = np.tile(availability_pattern(P).to_numpy(), R["candidate"].nunique())
    R["risk_is_calibrated_probability"] = np.isin(R["evidence_pattern"], pr.engine_v23.s.supported_patterns)
    R.to_csv(OUT / "cases_model_predictions.csv.gz", index=False)
    M = R.groupby("candidate").apply(cand.metrics, include_groups=False)
    M["runtime_ms_per_case_scoring"] = np.nan
    M.loc["v2.3 (frozen engine)", "runtime_ms_per_case_scoring"] = per_case_ms
    M.to_csv(OUT / "metrics.csv")
    # matched comparisons: v2.2's coverage (86.27%), development coverage (69%) and FR 5%
    mm = []
    for cov in (float(M.loc["V0 v2.2 (recorded)", "accept_pct"]) / 100, 0.69):
        for c, g in R.groupby("candidate"):
            mm.append({"candidate": c, **cand.matched(g, cov).to_dict()})
    pd.DataFrame(mm).to_csv(OUT / "matched.csv", index=False)
    # paired cluster bootstrap v2.3 - v2.2
    R2 = R.copy()
    R2["condition"] = "2018-2022"
    b = cand.boot_diff(R2, "2018-2022", "v2.3 (frozen engine)", "V0 v2.2 (recorded)", B=2000)
    b3 = cand.boot_diff(R2, "2018-2022", "v2.3 (frozen engine)", "V2", B=2000)
    pd.DataFrame([{"comparison": "v2.3 minus v2.2", "metric": k, "diff": v[0], "ci_lo": v[1], "ci_hi": v[2]} for k, v in b.items()] +
                 [{"comparison": "v2.3 minus conformal-only (V2)", "metric": k, "diff": v[0], "ci_lo": v[1], "ci_hi": v[2]} for k, v in b3.items()]
                 ).to_csv(OUT / "bootstrap.csv", index=False)
    R["label"] = np.where(R["ape"] <= 0.15, "reliable", np.where(R["ape"] > 0.3, "unreliable", "borderline"))
    pd.crosstab([R["candidate"], R["label"]], R["decision"]).to_csv(OUT / "confusion_matrices.csv")
    # calibration by crop, year, evidence pattern (v2.3)
    g3 = R[R.candidate == "v2.3 (frozen engine)"]
    cal = []
    for by in ("all", "crop", "year", "evidence_pattern"):
        groups = [("all", g3)] if by == "all" else list(g3.groupby(by))
        for k, h in groups:
            y = (h["ape"] > 0.3).to_numpy().astype(float)
            cal.append({"group": f"{by}={k}", "n": len(h), "unreliable": int(y.sum()), "mean_risk": h["risk"].mean(),
                        "observed": y.mean(), "ECE": cand.ece(y, h["risk"].to_numpy(), 5 if by != "all" else 10),
                        "assessable (>= 10 unreliable)": bool(y.sum() >= 10)})
    pd.DataFrame(cal).to_csv(OUT / "calibration_by_group.csv", index=False)
    # claims and other verification tasks: v2.3 must equal v2.2
    cl = []
    for k, lab in (("claims", "genuine official yields"), ("errors", "injected entry errors"), ("nohist", "no local history")):
        t = F[k]
        d23 = pr.engine_v23.score_table(t)["decision"].to_numpy()
        same = float((d23 == t["v22_decision"].to_numpy()).mean())
        cl.append({"task": lab, "n": len(t), "identical_to_v22_pct": 100 * same,
                   **{f"v2.3 {d.lower()}_pct": 100 * (d23 == d).mean() for d in ("ACCEPT", "REVIEW", "FLAG")},
                   **{f"v2.2 {d.lower()}_pct": 100 * (t["v22_decision"] == d).mean() for d in ("ACCEPT", "REVIEW", "FLAG")}})
    pd.DataFrame(cl).to_csv(OUT / "claims_regression.csv", index=False)
    pd.set_option("display.width", 250)
    print(M[["AUROC", "AUPRC", "Brier", "log_loss", "ECE", "mean_risk", "event_rate", "accept_pct", "review_pct", "flag_pct",
             "false_rejection_pct", "false_acceptance_pct", "non_acceptance_recall_pct", "flag_precision_pct", "flag_recall_pct",
             "flag_F1_pct", "unreliable_among_accepted_pct", "MAPE_accepted_pct", "AURC_pct"]].round(2).T.to_string())
    print(pd.read_csv(OUT / "bootstrap.csv").round(2).to_string(index=False))
    print(pd.DataFrame(cl).round(2).to_string(index=False))


if __name__ == "__main__":
    main()

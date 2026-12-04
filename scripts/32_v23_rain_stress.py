"""v2.3 stress test S1 - does missing rainfall make a verifier accept too much?

Why this test exists (amendment to the scripts/31 design, recorded in selection_amended.json): condition C2 of script
31 removes rainfall from the evaluation fold, but forward-chained models are trained only on years before 2017 and so
never see a rainfall-missing case; the rain_missing coefficient is then zero and C2 cannot reproduce the v2.2 failure.
The frozen v2.2 model failed because its training data contained the 59 rainfall-missing Rabi-2017 cases.

S1 reproduces that mechanism: for each held-out year Y = 2008..2016, every verifier is trained on ALL other development
years 2004-2017 (so the 2017 rainfall-missing subset is in training, as in the frozen model); the held-out year is
evaluated (a) as recorded and (b) with rainfall removed. Each method sets its thresholds from its own training data
exactly as it would in deployment (V0: v2.2 rules; V3-V5: Platt on training cases + the v2.3 policy).
This is a robustness stress test, not a temporal performance estimate (training contains later years).
Outputs: reports/tables/v23/s1_metrics.csv, s1_cases.csv.gz
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pramana.engine.v22 import EngineV22, RiskModelV22, V22Settings  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
cand = __import__("31_v23_verifier_candidates")
T = ROOT / "reports" / "tables"


def main():
    D = pd.read_csv(T / "v22" / "oof_cases.csv.gz", low_memory=False)
    D["y_model"] = np.sqrt(D["y_lo"] * D["y_hi"])
    rows = []
    for Y in range(2008, 2017):
        tr, te = D[D.year != Y], D[D.year == Y]
        variants = {"S1a as recorded": te, "S1b rainfall removed": cand.remove_rain(te)}
        r22 = RiskModelV22(C=0.1, target="three_class").fit(tr, tr["ape"])
        rel = tr["ape"] <= 0.15
        elig = (tr["in_n_prev"].fillna(0) >= 1) & (tr["c_historical"].fillna(0) >= 0.3)
        e22 = EngineV22(r22, V22Settings(tau_accept=float((tr["ape"] > 0.3).mean()),
                                         tau_flag=float(np.quantile(r22.predict_risk(tr[rel & elig]), 0.95)), z_flag=99.0,
                                         abstain_rule="no_history", claim_max_risk=True))
        for vn, t in variants.items():
            sc = e22.score_table(t)
            rows.append(cand.pack(t, "V0", vn, sc["risk"].to_numpy(), sc["decision"].to_numpy(), Y, e22.s.tau_accept, e22.s.tau_flag))
        for n in ("V3", "V4", "V5"):
            m = cand.fit_model(n, tr)
            raw_tr = m.raw_risk(tr)
            cal = LogisticRegression(C=1e6).fit(cand.logit(raw_tr)[:, None], (tr["ape"] > 0.3).astype(int))
            ta, tf = cand.thresholds(cal.predict_proba(cand.logit(raw_tr)[:, None])[:, 1], tr)
            for vn, t in variants.items():
                r = cal.predict_proba(cand.logit(m.raw_risk(t))[:, None])[:, 1]
                rows.append(cand.pack(t, n, vn, r, cand.decide(r, t, ta, tf), Y, ta, tf))
        print("Y", Y, flush=True)
    R = pd.concat(rows, ignore_index=True)
    R.to_csv(T / "v23" / "s1_cases.csv.gz", index=False)
    M = R.groupby(["condition", "candidate"]).apply(cand.metrics, include_groups=False).reset_index()
    M.to_csv(T / "v23" / "s1_metrics.csv", index=False)
    pd.set_option("display.width", 250)
    print(M[["condition", "candidate", "AUROC", "mean_risk", "event_rate", "accept_pct", "false_rejection_pct", "false_acceptance_pct",
             "non_acceptance_recall_pct", "flag_recall_pct", "unreliable_among_accepted_pct"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()

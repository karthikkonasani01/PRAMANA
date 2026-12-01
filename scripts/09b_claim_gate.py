"""Phase 6 follow-up (v2.1) - claim gate designed on OOF years only.

Why: on the frozen benchmark the pre-registered v2.0 engine accepted 11% of injected unit/entry errors
(category C), because its risk model was learned from the model's own prediction errors. The need was
discovered on the benchmark; the fix is designed and selected here on OOF years 2004-2011 only, using
injected entry errors from the same typology (scripts/07), and is then reported on the benchmark as a
post-hoc revision (not an independent result for category C).

Criterion (stated before computing): lowest acceptance of OOF entry errors, subject to OOF real-case
false rejection <= 5% and an acceptance loss on OOF real cases of at most 5 percentage points vs v2.0.
Ties -> simplest variant (order of VARIANTS).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pramana import config as C  # noqa: E402
from pramana.engine.v2 import EvidenceRiskModel  # noqa: E402
from pramana.evaluation.verifiers import sufficient_evidence, vetoes  # noqa: E402

T = C.REPORTS / "tables"
VARIANTS = ["v2.0 (no gate)", "G1: historical WARNING blocks ACCEPT (-> REVIEW)",
            "G2: G1 + historical WARNING with risk > tau_accept -> FLAG", "G3: any historical WARNING -> FLAG"]


def decide(t, risk, s, variant):
    veto, suff = vetoes(t), sufficient_evidence(t)
    hw = t["warn_historical"].fillna(False).astype(bool).to_numpy()
    dec = np.where(veto | (risk >= s["tau_flag"]), "FLAG", np.where((risk <= s["tau_accept"]) & suff, "ACCEPT", "REVIEW"))
    if variant.startswith(("G1", "G2")):
        dec = np.where((dec == "ACCEPT") & hw, "REVIEW", dec)
    if variant.startswith("G2"):
        dec = np.where(hw & (risk > s["tau_accept"]), "FLAG", dec)
    if variant.startswith("G3"):
        dec = np.where(hw, "FLAG", dec)
    return dec


def main():
    o = pd.read_csv(T / "p4_oof_cases.csv.gz")
    e = pd.read_csv(T / "p4_oof_entry_errors.csv.gz")
    s = yaml.safe_load((C.MODELS_DIR / "engine_v2.yaml").read_text())
    lab = o["label"].to_numpy()
    y01 = (lab == "unreliable").astype(int)
    fit = lab != "borderline"
    # out-of-sample risks: leave-one-year-out for real cases, model not fitted on that year for injected errors
    r_o, r_e = np.zeros(len(o)), np.zeros(len(e))
    for yr in sorted(o.year.unique()):
        tr = (o.year != yr).to_numpy() & fit
        m = EvidenceRiskModel(C=s["risk_model_C"]).fit(o[tr], y01[tr])
        r_o[(o.year == yr).to_numpy()] = m.predict_risk(o[o.year == yr])
        r_e[(e.year == yr).to_numpy()] = m.predict_risk(e[e.year == yr])
    rows = []
    base_acc = None
    for v in VARIANTS:
        do, de = decide(o, r_o, s, v), decide(e, r_e, s, v)
        acc = 100 * np.mean(do == "ACCEPT")
        base_acc = acc if base_acc is None else base_acc
        rows.append({"variant": v, "oof_real_accept_pct": acc, "oof_real_review_pct": 100 * np.mean(do == "REVIEW"),
                     "oof_real_false_rejection_pct": 100 * np.mean(do[lab == "reliable"] == "FLAG"),
                     "oof_real_unreliable_among_accepted_pct": 100 * np.mean(lab[do == "ACCEPT"] == "unreliable"),
                     "oof_entry_errors_accepted_pct": 100 * np.mean(de == "ACCEPT"),
                     "oof_entry_errors_flagged_pct": 100 * np.mean(de == "FLAG"),
                     "eligible": bool(100 * np.mean(do[lab == "reliable"] == "FLAG") <= 5.0 and base_acc - acc <= 5.0)})
    R = pd.DataFrame(rows)
    elig = R[R.eligible]
    chosen = elig.sort_values("oof_entry_errors_accepted_pct", kind="mergesort").iloc[0]["variant"]
    R.to_csv(T / "p6_claim_gate_selection_oof.csv", index=False)
    s2 = dict(s)
    s2["claim_gate"] = chosen
    s2["claim_gate_note"] = "v2.1: selected on OOF 2004-2011 (scripts/09b); need discovered on the benchmark (category C)"
    (C.MODELS_DIR / "engine_v2.yaml").write_text(yaml.safe_dump(s2, sort_keys=False))
    # the deployed engine (models/pramana_v2.joblib) uses the selected gate
    from pramana.pipeline import Pramana
    pr = Pramana.load(C.MODELS_DIR / "pramana_v2.joblib")
    pr.engine_v2.s.claim_gate = chosen.startswith("G1")
    pr.version = "2.1"
    pr.save(C.MODELS_DIR / "pramana_v2.joblib")
    pd.set_option("display.width", 250)
    print(R.round(2).to_string(index=False))
    print("chosen:", chosen)
    by = []
    for v in VARIANTS:
        de = decide(e, r_e, s, v)
        for t_, g in e.assign(dec=de).groupby("error_type"):
            by.append({"variant": v, "error_type": t_, "accepted_pct": 100 * (g.dec == "ACCEPT").mean(), "flagged_pct": 100 * (g.dec == "FLAG").mean()})
    pd.DataFrame(by).to_csv(T / "p6_claim_gate_by_error_type_oof.csv", index=False)


if __name__ == "__main__":
    main()

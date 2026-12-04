"""v2.3 - apply the selection rule of scripts/31 with the documented amendment (C2 reference -> stress test S1b).
Output: reports/tables/v23/selection_amended.json"""
import json
from pathlib import Path

import pandas as pd

T = Path(__file__).resolve().parents[1] / "reports" / "tables" / "v23"
M, S = pd.read_csv(T / "cand_metrics.csv"), pd.read_csv(T / "s1_metrics.csv")
orig = json.loads((T / "selection.json").read_text())
g = lambda D, c, k: D[(D.candidate == c) & (D.condition == k)].iloc[0]  # noqa: E731
v0 = g(S, "V0", "S1b rainfall removed")
res, chosen = {}, None
for c in ("V3", "V4", "V5"):
    a, b = g(M, c, "C1 as recorded"), g(S, c, "S1b rainfall removed")
    checks = {"C1 false rejection <= 5.5%": a.false_rejection_pct <= 5.5, "C1 coverage >= 50%": a.accept_pct >= 50,
              "C1 unreliable among accepted <= 10%": a.unreliable_among_accepted_pct <= 10,
              "S1b false rejection <= 5.5%": b.false_rejection_pct <= 5.5, "S1b coverage >= 50%": b.accept_pct >= 50,
              "S1b unreliable among accepted <= 10%": b.unreliable_among_accepted_pct <= 10,
              "S1b false acceptance >= 10 points below V0": b.false_acceptance_pct <= v0.false_acceptance_pct - 10}
    res[c] = {"checks": {k: bool(v) for k, v in checks.items()}, "qualified": bool(all(checks.values())),
              "S1b_false_acceptance": float(b.false_acceptance_pct), "C1_AUROC": float(a.AUROC)}
notes = []
for c in ("V3", "V4", "V5"):
    if not res[c]["qualified"]:
        continue
    if chosen is None:
        chosen = c
        continue
    boot = orig["bootstrap_vs_V0_C1"]
    fa_gain = res[chosen]["S1b_false_acceptance"] - res[c]["S1b_false_acceptance"]
    notes.append(f"{c} not preferred over {chosen}: S1b false acceptance lower by {fa_gain:.1f} points (< 5 needed); "
                 f"C1 AUROC vs V0 {boot[c]['AUROC'][0]:+.2f} (CI {boot[c]['AUROC'][1]:.2f} to {boot[c]['AUROC'][2]:.2f}) vs "
                 f"{chosen} {boot[chosen]['AUROC'][0]:+.2f}: no CI-supported gain")
    if fa_gain >= 5:
        chosen = c
a, b = g(M, chosen + "+V6", "C1 as recorded"), g(M, chosen, "C1 as recorded")
v6 = bool(abs(a.accept_pct - b.accept_pct) <= 2 and abs(a.false_acceptance_pct - b.false_acceptance_pct) <= 1)
out = {"amendment": "Condition C2 of the original rule compared against a forward-chained V0 that never saw a "
                    "rainfall-missing training case, so C2 could not reproduce the v2.2 failure (V0: C1 false acceptance 36.3%, "
                    "C2 35.8%). The C2 reference was replaced by stress test S1b (scripts/32), which reproduces the "
                    "mechanism (V0 false acceptance 33.0% -> 55.5%). All other conditions are unchanged.",
       "S1b_V0_false_acceptance": float(v0.false_acceptance_pct), "candidates": res, "chosen_estimator": chosen,
       "notes": notes, "adopt_V6_pattern_abstention": v6,
       "V6_C1_effect": {"coverage_change": float(a.accept_pct - b.accept_pct), "false_acceptance_change": float(a.false_acceptance_pct - b.false_acceptance_pct)}}
(T / "selection_amended.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))

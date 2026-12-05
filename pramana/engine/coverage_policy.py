"""Optional coverage-based acceptance policy (post-validation Work Package A).

Wraps the frozen EngineV23 without changing it. With the default (mode = "threshold") the output is exactly the
v2.3 output. With mode = "coverage", the ACCEPT set for MODEL PREDICTIONS is re-chosen per group (default: year):
cases are ranked by v2.3 risk (Part A vetoes rank as 1.0) and a case is ACCEPTED only if it is eligible and lies in
the lowest-risk `share` of the group's model-prediction cases. Eligible = would be allowed to be accepted by v2.3
apart from the threshold: sufficient evidence, no Historical warning, no veto, not FLAGGED.
FLAG decisions, vetoes, claims (submitted values), risks and risk labels are unchanged.

Why: an absolute risk threshold accepts more when the unreliable rate falls (12.9% -> 7.4%, 2008-17 -> 2018-22),
while a fixed accepted share does not drift (VERIFICATION_PERFORMANCE_BOTTLENECK_REPORT.md).
Limitation: the rule needs a batch (a year of records); for a single case use the default threshold mode.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from pramana.engine.v23 import _b

ACCEPT, REVIEW = "ACCEPT", "REVIEW"


@dataclass
class CoveragePolicy:
    mode: str = "threshold"          # "threshold" (v2.3, default) or "coverage"
    share: float = 1.0               # accepted share of model-prediction cases per group (coverage mode)
    group: str = "year"


class CoverageEngine:
    def __init__(self, engine_v23, policy: CoveragePolicy | None = None):
        self.engine, self.policy = engine_v23, policy or CoveragePolicy()

    def score_table(self, t: pd.DataFrame) -> pd.DataFrame:
        out = self.engine.score_table(t)
        if self.policy.mode == "threshold":
            return out
        if self.policy.mode != "coverage":
            raise ValueError(self.policy.mode)
        if not 0.0 < self.policy.share <= 1.0:
            raise ValueError("share must be in (0, 1]")
        out = out.copy()
        pred = ~out["is_claim"].to_numpy(bool)
        veto = out["veto"].to_numpy(bool)
        hw = _b(t["warn_historical"])
        dec = out["decision"].to_numpy(object).copy()
        reason = out["decision_reason"].to_numpy(object).copy()
        eligible = pred & out["sufficient_evidence"].to_numpy(bool) & ~hw & ~veto & (dec != "FLAG")
        score = np.where(veto, 1.0, out["risk"].to_numpy(float))
        groups = t[self.policy.group].to_numpy() if self.policy.group in t else np.zeros(len(t))
        inside = np.zeros(len(t), bool)
        for g in pd.unique(groups):
            idx = np.where((groups == g) & pred)[0]
            k = int(np.floor(self.policy.share * len(idx) + 1e-9))
            order = idx[np.argsort(score[idx], kind="stable")]
            inside[order[:k]] = True
        new_acc = eligible & inside
        drop = pred & (dec == ACCEPT) & ~new_acc
        add = new_acc & (dec != ACCEPT)
        dec[drop], reason[drop] = REVIEW, "outside the accepted low-risk share (coverage policy)"
        dec[add], reason[add] = ACCEPT, "within the accepted low-risk share, sufficient evidence (coverage policy)"
        out["decision"], out["decision_reason"] = dec, reason
        out["acceptance_mode"] = f"coverage {self.policy.share:.2f} per {self.policy.group}"
        return out

"""PRAMANA Verification Engine (slide 8).

    Agronomic Consistency Score (ACS) = weighted agent scores - uncertainty penalty

    S   = sum_a w_a c_a s_a / sum_a w_a c_a        (agents that abstain drop out)
    U   = l_model * u_model + l_ood * u_ood + l_cov * (1 - coverage)
          coverage = sum_a w_a c_a / sum_a w_a      (how much evidence we actually had)
    ACS = clip(S - U, 0, 1)

Decision
    any CRITICAL finding (veto)                -> FLAG
    ACS >= accept_threshold                    -> ACCEPT
        ... unless >= 2 agents raise WARNINGs  -> REVIEW (corroboration rule)
    flag_threshold <= ACS < accept_threshold   -> REVIEW
    ACS < flag_threshold                       -> FLAG

The engine is deterministic and rule-based: the same inputs always give the same
decision, and every decision carries the evidence that produced it. No LLM is involved.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from pramana import config as C
from pramana.agents.base import CRITICAL, INFO, SEVERITY_RANK, WARNING, AgentReport

AGENTS = ["historical", "crop_requirement", "weather", "soil"]
AGENT_LABEL = {"historical": "Historical Evidence", "crop_requirement": "Crop Requirement",
               "weather": "Weather", "soil": "Soil", "yield_prediction": "Yield Prediction"}
ACCEPT, REVIEW, FLAG = "ACCEPT", "REVIEW", "FLAG"


@dataclass
class EngineSettings:
    weights: dict
    lambda_model: float
    lambda_ood: float
    lambda_coverage: float
    ood_ramp: tuple
    accept_threshold: float
    flag_threshold: float
    critical_veto: bool = True
    corroboration_rule: bool = True
    active_agents: list = field(default_factory=lambda: list(AGENTS))

    @classmethod
    def from_config(cls, cfg: dict | None = None, **overrides) -> "EngineSettings":
        cfg = cfg or C.engine_config()
        up, dec = cfg["uncertainty_penalty"], cfg["decision"]
        s = cls(weights=dict(cfg["weights"]), lambda_model=up["lambda_model"], lambda_ood=up["lambda_ood"],
                lambda_coverage=up["lambda_coverage"], ood_ramp=tuple(up["ood_ramp"]),
                accept_threshold=dec["accept_threshold"], flag_threshold=dec["flag_threshold"],
                critical_veto=dec["critical_veto"], corroboration_rule=dec["corroboration_rule"])
        for k, v in overrides.items():
            setattr(s, k, v)
        return s

    def copy(self, **overrides) -> "EngineSettings":
        d = dict(self.__dict__)
        d["weights"] = dict(self.weights)
        d["active_agents"] = list(self.active_agents)
        d.update(overrides)
        return EngineSettings(**d)


@dataclass
class VerificationResult:
    decision: str
    acs: float
    weighted_score: float
    penalty: float
    penalty_parts: dict
    coverage: float
    vetoes: list
    warning_agents: list
    reasons: list
    explanation: str
    reports: dict

    def to_dict(self) -> dict:
        return {
            "decision": self.decision,
            "agronomic_consistency_score": round(self.acs, 4),
            "weighted_agent_score": round(self.weighted_score, 4),
            "uncertainty_penalty": round(self.penalty, 4),
            "penalty_parts": {k: round(v, 4) for k, v in self.penalty_parts.items()},
            "evidence_coverage": round(self.coverage, 4),
            "vetoes": self.vetoes,
            "warning_agents": self.warning_agents,
            "reasons": self.reasons,
            "explanation": self.explanation,
            "agents": {k: v.to_dict() for k, v in self.reports.items()},
        }


def _ramp(x, lo, hi):
    return np.clip((np.asarray(x, float) - lo) / (hi - lo), 0.0, 1.0)


class VerificationEngine:
    def __init__(self, settings: EngineSettings | None = None):
        self.s = settings or EngineSettings.from_config()

    # ------------------------------------------------------------------ vectorised core
    def score_table(self, t: pd.DataFrame, settings: EngineSettings | None = None) -> pd.DataFrame:
        """`t` has, per agent a: s_<a>, c_<a>, crit_<a>, warn_<a>; plus u_model and ood.
        Returns ACS, penalty parts and the decision for every row."""
        s = settings or self.s
        num = np.zeros(len(t)); den = np.zeros(len(t)); wsum = 0.0
        crit = np.zeros(len(t), bool); nwarn = np.zeros(len(t), int)
        for a in s.active_agents:
            w = s.weights.get(a, 0.0)
            if w <= 0:
                continue
            sc = t[f"s_{a}"].to_numpy(float)
            cf = np.where(np.isnan(sc), 0.0, t[f"c_{a}"].to_numpy(float))
            num += w * cf * np.nan_to_num(sc)
            den += w * cf
            wsum += w
            crit |= t[f"crit_{a}"].to_numpy(bool)
            nwarn += t[f"warn_{a}"].to_numpy(bool).astype(int)
        S = np.where(den > 0, num / np.maximum(den, 1e-12), 0.5)
        coverage = den / wsum if wsum > 0 else np.zeros(len(t))
        u_model = t["u_model"].to_numpy(float)
        u_ood = _ramp(t["ood"], *s.ood_ramp)
        pen_m, pen_o, pen_c = s.lambda_model * u_model, s.lambda_ood * u_ood, s.lambda_coverage * (1 - coverage)
        acs = np.clip(S - pen_m - pen_o - pen_c, 0, 1)

        dec = np.where(acs >= s.accept_threshold, ACCEPT, np.where(acs >= s.flag_threshold, REVIEW, FLAG)).astype(object)
        if s.corroboration_rule:
            dec = np.where((dec == ACCEPT) & (nwarn >= 2), REVIEW, dec)
        if s.critical_veto:
            dec = np.where(crit, FLAG, dec)
        return pd.DataFrame({"acs": acs, "weighted_score": S, "pen_model": pen_m, "pen_ood": pen_o, "pen_coverage": pen_c,
                             "coverage": coverage, "veto": crit, "n_warning_agents": nwarn, "decision": dec}, index=t.index)

    # ------------------------------------------------------------------ single case (API / dashboard)
    @staticmethod
    def table_row(reports: dict, u_model: float, ood: float) -> dict:
        row = {"u_model": u_model, "ood": ood}
        for a in AGENTS:
            r = reports.get(a)
            row[f"s_{a}"] = np.nan if (r is None or r.abstained) else r.score
            row[f"c_{a}"] = 0.0 if (r is None or r.abstained) else r.confidence
            row[f"crit_{a}"] = bool(r is not None and any(e.severity == CRITICAL for e in r.evidence))
            row[f"warn_{a}"] = bool(r is not None and any(e.severity == WARNING for e in r.evidence))
        return row

    def verify(self, reports: dict, yield_report: AgentReport | None, u_model: float, ood: float) -> VerificationResult:
        row = pd.DataFrame([self.table_row(reports, u_model, ood)])
        out = self.score_table(row).iloc[0]
        vetoes = [f"{AGENT_LABEL[a]}: {e.message}" for a, r in reports.items() if a in self.s.active_agents
                  for e in r.evidence if e.severity == CRITICAL]
        warn_agents = [AGENT_LABEL[a] for a, r in reports.items()
                       if a in self.s.active_agents and any(e.severity == WARNING for e in r.evidence)]
        reasons = self._reasons(reports)
        parts = {"model_uncertainty": float(out.pen_model), "unusual_inputs": float(out.pen_ood),
                 "missing_evidence": float(out.pen_coverage)}
        all_reports = dict(reports)
        if yield_report is not None:
            all_reports["yield_prediction"] = yield_report
        res = VerificationResult(str(out.decision), float(out.acs), float(out.weighted_score),
                                 float(out.pen_model + out.pen_ood + out.pen_coverage), parts, float(out.coverage),
                                 vetoes, warn_agents, reasons, "", all_reports)
        res.explanation = self._explain(res)
        return res

    def _reasons(self, reports: dict, top: int = 4) -> list[str]:
        cand = []
        for a, r in reports.items():
            if a not in self.s.active_agents or r.abstained:
                continue
            w = self.s.weights.get(a, 0) * r.confidence
            for e in r.evidence:
                if SEVERITY_RANK[e.severity] >= SEVERITY_RANK[INFO]:
                    impact = w * e.weight * (1 - e.score)
                    cand.append((SEVERITY_RANK[e.severity], impact, f"{AGENT_LABEL[a]} - {e.message}"))
        cand.sort(key=lambda x: (-x[0], -x[1]))
        return [c[2] for c in cand[:top]]

    def _explain(self, res: VerificationResult) -> str:
        head = {ACCEPT: "ACCEPT - the prediction is consistent with the independent agronomic evidence.",
                REVIEW: "REVIEW - the evidence is mixed; a person should check this prediction before use.",
                FLAG: "FLAG - the prediction is inconsistent with the agronomic evidence and should not be trusted."}[res.decision]
        parts = [head, f"Agronomic consistency score {res.acs:.2f} (agents {res.weighted_score:.2f}, uncertainty penalty {res.penalty:.2f})."]
        if res.vetoes:
            parts.append("Critical finding: " + res.vetoes[0])
        elif len(res.warning_agents) >= 2 and res.decision == REVIEW and res.acs >= self.s.accept_threshold:
            parts.append("Warnings from " + " and ".join(res.warning_agents) + " (two independent agents) prevent acceptance.")
        if res.reasons and not res.vetoes:
            parts.append("Main evidence: " + res.reasons[0])
        return " ".join(parts)

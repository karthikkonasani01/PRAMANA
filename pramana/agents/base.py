"""Shared building blocks for the PRAMANA agents.

Every agent answers the same question from its own evidence source:
    "Is this candidate yield consistent with what MY evidence says?"

and returns an AgentReport:
    score       0..1   (1 = the evidence fully supports the prediction)
    confidence  0..1   (how much evidence the agent actually had; 0 = abstained)
    evidence    list of Evidence items, each with its own score, severity and message
    flags       short risk codes, e.g. HEAT_STRESS, OUTSIDE_HISTORICAL_ENVELOPE

Evidence items are of three kinds
    plausibility  is the input physically possible?            (violations are CRITICAL)
    condition     do the inputs suit the crop?                 (agronomic suitability)
    consistency   does the predicted yield agree with what the conditions imply?

The agent score is a weighted geometric mean of its item scores, so one very low
item pulls the score down strongly (Liebig's law of the minimum, in spirit).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

OK, INFO, WARNING, CRITICAL = "OK", "INFO", "WARNING", "CRITICAL"
SEVERITY_RANK = {OK: 0, INFO: 1, WARNING: 2, CRITICAL: 3}


@dataclass
class Evidence:
    check: str
    kind: str                      # plausibility | condition | consistency
    score: float                   # 0..1
    severity: str = OK
    message: str = ""
    value: Any = None
    expected: str | None = None
    source: str | None = None
    weight: float = 1.0

    def to_dict(self) -> dict:
        d = asdict(self)
        if isinstance(d["value"], float):
            d["value"] = round(d["value"], 4)
        d["score"] = round(float(d["score"]), 4)
        return d


@dataclass
class AgentReport:
    agent: str
    score: float | None
    confidence: float
    evidence: list[Evidence] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    extras: dict = field(default_factory=dict)      # numbers worth showing (expected yield, |z|, ...)

    @property
    def abstained(self) -> bool:
        return self.score is None or self.confidence <= 0

    @property
    def max_severity(self) -> str:
        if not self.evidence:
            return OK
        return max((e.severity for e in self.evidence), key=lambda s: SEVERITY_RANK[s])

    def to_dict(self) -> dict:
        return {
            "agent": self.agent,
            "score": None if self.score is None else round(float(self.score), 4),
            "confidence": round(float(self.confidence), 4),
            "abstained": self.abstained,
            "max_severity": self.max_severity,
            "flags": self.flags,
            "extras": {k: (round(float(v), 4) if isinstance(v, (int, float)) else v) for k, v in self.extras.items()},
            "evidence": [e.to_dict() for e in self.evidence],
        }


class Agent:
    """Base class. Subclasses implement `check(case) -> AgentReport`."""

    name = "agent"

    def fit(self, history):  # optional
        return self

    def check(self, case: dict) -> AgentReport:  # pragma: no cover - interface
        raise NotImplementedError

    @staticmethod
    def finish(name: str, items: list[Evidence], confidence: float, flags: list[str]) -> AgentReport:
        if not items or confidence <= 0:
            return AgentReport(name, None, 0.0, items, flags)
        return AgentReport(name, weighted_geomean([e.score for e in items], [e.weight for e in items]), confidence, items, flags)


# ----------------------------------------------------------------------------- math helpers
def is_missing(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def trapezoid(x: float, a: float, b: float, c: float, d: float) -> float:
    """1 inside the optimal range [b, c]; falls linearly to 0 at the absolute limits a and d."""
    if x <= a or x >= d:
        return 0.0
    if b <= x <= c:
        return 1.0
    if x < b:
        return (x - a) / (b - a) if b > a else 1.0
    return (d - x) / (d - c) if d > c else 1.0


def ramp_down(x: float, full_until: float, zero_at: float) -> float:
    """1 while x <= full_until, then linear to 0 at zero_at (zero_at > full_until)."""
    if x <= full_until:
        return 1.0
    if x >= zero_at:
        return 0.0
    return 1.0 - (x - full_until) / (zero_at - full_until)


def ramp_up(x: float, zero_until: float, full_at: float) -> float:
    """0 while x <= zero_until, then linear to 1 at full_at."""
    if x <= zero_until:
        return 0.0
    if x >= full_at:
        return 1.0
    return (x - zero_until) / (full_at - zero_until)


def weighted_geomean(scores, weights, floor: float = 0.02) -> float:
    tot = sum(weights)
    if tot <= 0:
        return 1.0
    return math.exp(sum(w * math.log(max(min(s, 1.0), floor)) for s, w in zip(scores, weights)) / tot)


def severity_from_score(score: float, warn_below: float = 0.5, info_below: float = 0.9) -> str:
    if score < warn_below:
        return WARNING
    if score < info_below:
        return INFO
    return OK


def rainfed_dependency(crop: str, state: str, crop_cfg: dict) -> float:
    over = crop_cfg.get("rainfed_dependency_state", {}).get(state, {})
    return float(over.get(crop, crop_cfg["crops"][crop]["rainfed_dependency"]))

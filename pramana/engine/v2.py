"""PRAMANA v2 verification: two parts, kept separate on purpose.

Part A - agronomic validity (deterministic)
    Any CRITICAL evidence from an active agent (physically impossible weather or soil values, a yield far
    outside the record's own history envelope, above the crop's yield ceiling, an invalid season) -> FLAG.
    These rules are documented in reports/AGRONOMIC_THRESHOLD_REGISTER.csv.

Part B - statistical reliability (learned on rolling-origin OOF cases, years 2004-2011 only)
    risk = P(prediction error > 30% | evidence), a regularised logistic regression over a small set of
    evidence features from the agents and the yield model (fusion_features). It is an estimated
    probability only to the extent its calibration holds (reports/VERIFICATION_CALIBRATION_REPORT.md).

Decision
    Part A veto                                   -> FLAG
    (v2.1 claim gate) Historical WARNING          -> never ACCEPT (REVIEW at most)
    risk >= tau_flag                              -> FLAG
    risk <= tau_accept and sufficient evidence    -> ACCEPT
    otherwise                                     -> REVIEW
    sufficient evidence = the Historical agent has evidence (confidence >= min_hist_confidence) and the
    crop-state-season was seen when the model was trained (ood < 1).

The Agronomic Consistency Score (ACS) of v1 is still computed and shown as a consistency score; it is not
the decision variable and not a probability.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from pramana.engine.verification_engine import ACCEPT, AGENTS, FLAG, REVIEW

# raw evidence available for every case (prefixed "in_" in the agent table)
RISK_INPUTS = ["crop", "rain_dep_pct", "t2m", "tmax", "tmin_winter", "rh", "srad", "gwr", "soil_ph", "soil_oc_pct",
               "soil_clay_pct", "sd_log", "n_prev", "lag1_log", "mean3_log", "lag1_log_missing", "district_log_missing"]
MONO_NUMERIC = ["rain_dep_pct", "t2m", "tmax", "tmin_winter", "rh", "srad", "gwr", "soil_ph", "soil_oc_pct", "soil_clay_pct",
                "sd_log", "n_prev", "lag1_log_missing", "district_log_missing", "dev_mean3", "dev_lag1", "log_rel_width", "ood"]

FUSION_FEATURES = ["hist_inconsistency", "hist_confidence", "hist_deviation", "log_rel_width", "ood",
                   "crop_req_inconsistency", "weather_inconsistency", "soil_inconsistency", "n_warning", "weather_stress"]


def fusion_features(t: pd.DataFrame) -> pd.DataFrame:
    """Evidence features from an agent table (Pramana.agent_table output)."""
    f = pd.DataFrame(index=t.index)
    f["hist_inconsistency"] = (1 - t["s_historical"]).fillna(0.5)
    f["hist_confidence"] = t["c_historical"].fillna(0.0)
    dev = np.log(t["y_pred"] / t["hist_expected"]).abs()
    f["hist_deviation"] = dev.replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(0, 3)
    f["log_rel_width"] = np.log(t["rel_width"].clip(lower=1e-3))
    f["ood"] = t["ood"].fillna(1.0)
    f["crop_req_inconsistency"] = (1 - t["s_crop_requirement"]).fillna(0.0)
    f["weather_inconsistency"] = (1 - t["s_weather"]).fillna(0.0)
    f["soil_inconsistency"] = (1 - t["s_soil"]).fillna(0.0)
    f["n_warning"] = t["n_warning"].fillna(0)
    f["weather_stress"] = t["weather_stress"].fillna(0.0)
    return f


@dataclass
class FusionModel:
    """L2-regularised logistic regression P(unreliable) on standardised evidence features."""
    features: list = field(default_factory=lambda: list(FUSION_FEATURES))
    C: float = 1.0

    def fit(self, t: pd.DataFrame, y: np.ndarray) -> "FusionModel":
        X = fusion_features(t)[self.features]
        self.scaler_ = StandardScaler().fit(X)
        self.lr_ = LogisticRegression(C=self.C, max_iter=2000).fit(self.scaler_.transform(X), y)
        return self

    def predict_risk(self, t: pd.DataFrame) -> np.ndarray:
        X = fusion_features(t)[self.features]
        return self.lr_.predict_proba(self.scaler_.transform(X))[:, 1]

    def coefficients(self) -> dict:
        return {"intercept": float(self.lr_.intercept_[0]),
                **{f: float(c) for f, c in zip(self.features, self.lr_.coef_[0])},
                "feature_means": dict(zip(self.features, map(float, self.scaler_.mean_))),
                "feature_scales": dict(zip(self.features, map(float, self.scaler_.scale_)))}


def raw_features(t: pd.DataFrame, fill: dict | None = None) -> pd.DataFrame:
    """Raw evidence for the single-verifier risk model: the same weather, soil and history information the
    agents receive, plus the candidate's deviation from its recent history and the model uncertainty."""
    x = pd.DataFrame(index=t.index)
    for c in MONO_NUMERIC[:14]:
        x[c] = pd.to_numeric(t[f"in_{c}"], errors="coerce")
    ly = np.log(t["y_pred"].clip(lower=1e-6))
    x["dev_mean3"] = (ly - t["in_mean3_log"]).abs()
    x["dev_lag1"] = (ly - t["in_lag1_log"]).abs()
    x["log_rel_width"] = np.log(t["rel_width"].clip(lower=1e-3))
    x["ood"] = t["ood"]
    x = x.replace([np.inf, -np.inf], np.nan)
    return x.fillna(fill) if fill is not None else x


@dataclass
class EvidenceRiskModel:
    """V7 - one regularised logistic regression P(unreliable) on the raw evidence (no agent structure)."""
    C: float = 1.0
    exclude: tuple = ()          # raw features left out (ablations)

    def fit(self, t: pd.DataFrame, y: np.ndarray) -> "EvidenceRiskModel":
        from sklearn.preprocessing import OneHotEncoder
        X = raw_features(t).drop(columns=list(self.exclude))
        self.fill_ = X.median().to_dict()
        X = X.fillna(self.fill_)
        self.enc_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(t[["in_crop"]].astype(str))
        Z = np.hstack([X.to_numpy(), self.enc_.transform(t[["in_crop"]].astype(str))])
        self.scaler_ = StandardScaler().fit(Z)
        self.lr_ = LogisticRegression(C=self.C, max_iter=5000).fit(self.scaler_.transform(Z), y)
        self.names_ = list(X.columns) + [f"crop={c}" for c in self.enc_.categories_[0]]
        return self

    def predict_risk(self, t: pd.DataFrame) -> np.ndarray:
        X = raw_features(t).drop(columns=list(getattr(self, "exclude", ()))).fillna(self.fill_)
        Z = np.hstack([X.to_numpy(), self.enc_.transform(t[["in_crop"]].astype(str))])
        return self.lr_.predict_proba(self.scaler_.transform(Z))[:, 1]

    def coefficients(self) -> dict:
        return {"intercept": float(self.lr_.intercept_[0]), **{n: float(c) for n, c in zip(self.names_, self.lr_.coef_[0])}}


@dataclass
class V2Settings:
    tau_accept: float
    tau_flag: float
    min_hist_confidence: float = 0.3
    require_seen_combination: bool = True
    critical_veto: bool = True
    corroboration_rule: bool = False
    claim_gate: bool = False          # v2.1: a Historical-agent WARNING blocks ACCEPT (-> REVIEW); scripts/09b
    active_agents: list = field(default_factory=lambda: list(AGENTS))

    def to_yaml(self, path, extra: dict | None = None):
        d = {k: v for k, v in self.__dict__.items()}
        d.update(extra or {})
        path.write_text(yaml.safe_dump(d, sort_keys=False))


class TwoPartEngine:
    def __init__(self, risk_model, settings: V2Settings):
        self.risk_model, self.s = risk_model, settings

    def score_table(self, t: pd.DataFrame) -> pd.DataFrame:
        risk = self.risk_model.predict_risk(t)
        act = self.s.active_agents
        veto = np.zeros(len(t), bool)
        if self.s.critical_veto:
            for a in act:
                veto |= t[f"crit_{a}"].fillna(False).astype(bool).to_numpy()
        sufficient = t["c_historical"].fillna(0).to_numpy() >= self.s.min_hist_confidence
        if self.s.require_seen_combination:
            sufficient &= t["ood"].fillna(1).to_numpy() < 1.0
        nwarn = sum(t[f"warn_{a}"].fillna(False).astype(bool).to_numpy().astype(int) for a in act)
        dec = np.where(veto, FLAG, np.where(risk >= self.s.tau_flag, FLAG,
                       np.where((risk <= self.s.tau_accept) & sufficient, ACCEPT, REVIEW)))
        if getattr(self.s, "claim_gate", False) and "historical" in act:
            hw = t["warn_historical"].fillna(False).astype(bool).to_numpy()
            dec = np.where((dec == ACCEPT) & hw, REVIEW, dec)
        if self.s.corroboration_rule:
            dec = np.where((dec == ACCEPT) & (nwarn >= 2), REVIEW, dec)
        reason = np.where(veto, "agronomic contradiction (Part A veto)",
                 np.where(risk >= self.s.tau_flag, "high estimated error risk",
                 np.where(dec == ACCEPT, "low estimated error risk, sufficient evidence",
                 np.where((risk <= self.s.tau_accept) & sufficient, "historical evidence warns (claim gate)",
                 np.where(~sufficient & (risk <= self.s.tau_accept), "insufficient evidence", "intermediate risk")))))
        return pd.DataFrame({"risk": risk, "veto": veto, "sufficient_evidence": sufficient, "n_warning_agents": nwarn,
                             "decision": dec, "decision_reason": reason}, index=t.index)

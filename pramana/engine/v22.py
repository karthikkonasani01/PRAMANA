"""PRAMANA v2.2 verification engine (the v2.1 engine in engine/v2.py is unchanged and still loadable).

Changes from v2.1, each tested in scripts/23_v22_verifiers.py on development years only:
1. Risk = P(|candidate - official| / official > 30%) estimated from ALL rolling-origin cases (v2.1 fitted on reliable
   vs unreliable cases only, so its output was P(error > 30% | error not 15-30%) and over-stated the unconditional
   probability).
2. A candidate that differs from the model's own prediction (a claimed / reported yield) is judged by its position
   against the calibrated interval: z = |log(candidate / prediction)| / log(upper / prediction). z > 1 means outside
   the 80% interval. The error-risk model (learned on prediction errors) is not used to FLAG claims.
3. Abstention: without sufficient evidence (no usable history, crop-state-season never seen, or an interval that is
   not calibrated) the engine returns REVIEW, never a risk-based FLAG. Part A vetoes still FLAG.
4. Inputs from NASA POWER and SoilGrids are not used (provenance unverified; FINAL_DATASET_VERIFICATION.md).

Decision
    Part A veto (CRITICAL finding of an agent)                                    -> FLAG
    claim:      z > z_flag                                                        -> FLAG
                z > 1 or Historical WARNING or insufficient evidence             -> REVIEW
                (v2.2b) error risk > tau_accept                                   -> REVIEW
                otherwise                                                         -> ACCEPT
    prediction: risk >= tau_flag and a risk FLAG is allowed (see abstain_rule)    -> FLAG
                insufficient evidence                                             -> REVIEW (abstain)
                risk <= tau_accept and no Historical WARNING                      -> ACCEPT
                otherwise                                                         -> REVIEW
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from pramana.engine.verification_engine import ACCEPT, AGENTS, FLAG, REVIEW

V22_NUMERIC = ["rain_dep_pct", "rain_missing", "sd_log", "n_prev", "lag1_log_missing", "district_log_missing",
               "dev_mean3", "dev_lag1", "log_rel_width", "ood", "interval_calibrated", "hist_abs_z", "weather_stress"]


def candidate_position(t: pd.DataFrame) -> np.ndarray:
    """z = |log(candidate / model prediction)| / log(upper bound / model prediction); 0 for the model's own prediction."""
    ym = t["y_model"].to_numpy(float)
    half = np.log(np.maximum(t["y_hi"].to_numpy(float), ym * (1 + 1e-9)) / ym)
    return np.abs(np.log(t["y_pred"].to_numpy(float) / ym)) / half


def is_claim(t: pd.DataFrame) -> np.ndarray:
    return np.abs(np.log(t["y_pred"].to_numpy(float) / t["y_model"].to_numpy(float))) > 1e-9


def features_v22(t: pd.DataFrame) -> pd.DataFrame:
    x = pd.DataFrame(index=t.index)
    dep = pd.to_numeric(t["in_rain_dep_pct"], errors="coerce")
    x["rain_dep_pct"] = dep.clip(-90, 200)
    x["rain_missing"] = dep.isna().astype(float)
    for c in ("sd_log", "n_prev", "lag1_log_missing", "district_log_missing"):
        x[c] = pd.to_numeric(t[f"in_{c}"], errors="coerce")
    ly = np.log(t["y_pred"].clip(lower=1e-6))
    x["dev_mean3"] = (ly - t["in_mean3_log"]).abs()
    x["dev_lag1"] = (ly - t["in_lag1_log"]).abs()
    x["log_rel_width"] = np.log(t["rel_width"].clip(lower=1e-3))
    x["ood"] = t["ood"]
    x["interval_calibrated"] = t.get("interval_calibrated", pd.Series(1.0, index=t.index)).astype(float)
    x["hist_abs_z"] = t["hist_abs_z"].clip(upper=10)
    x["weather_stress"] = t["weather_stress"]
    return x.replace([np.inf, -np.inf], np.nan)


@dataclass
class RiskModelV22:
    """Logistic risk of a > 30% error. target: 'all' (positive = APE > 30%, every case; v2.2),
    'conditional' (v2.1: borderline cases removed), 'three_class' (multinomial; risk = P(unreliable))."""
    C: float = 0.1
    target: str = "all"

    def _z(self, t):
        X = features_v22(t).fillna(self.fill_)
        return self.scaler_.transform(np.hstack([X.to_numpy(), self.enc_.transform(t[["in_crop"]].astype(str))]))

    def fit(self, t: pd.DataFrame, ape: np.ndarray) -> "RiskModelV22":
        ape = np.asarray(ape, float)
        if self.target == "conditional":
            keep = (ape <= 0.15) | (ape > 0.30)
            t, y = t[keep], (ape[keep] > 0.30).astype(int)
        elif self.target == "three_class":
            y = np.where(ape <= 0.15, 0, np.where(ape > 0.30, 2, 1))
        else:
            y = (ape > 0.30).astype(int)
        X = features_v22(t)
        self.fill_ = X.median().fillna(0.0).to_dict()
        self.enc_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(t[["in_crop"]].astype(str))
        Z = np.hstack([X.fillna(self.fill_).to_numpy(), self.enc_.transform(t[["in_crop"]].astype(str))])
        self.scaler_ = StandardScaler().fit(Z)
        self.lr_ = LogisticRegression(C=self.C, max_iter=5000).fit(self.scaler_.transform(Z), y)
        self.names_ = list(X.columns) + [f"crop={c}" for c in self.enc_.categories_[0]]
        return self

    def predict_risk(self, t: pd.DataFrame) -> np.ndarray:
        p = self.lr_.predict_proba(self._z(t))
        return p[:, -1]

    def coefficients(self) -> dict:
        c = self.lr_.coef_[-1]
        return {"intercept": float(self.lr_.intercept_[-1]), **{n: float(v) for n, v in zip(self.names_, c)}}


@dataclass
class V22Settings:
    tau_accept: float
    tau_flag: float
    z_flag: float
    min_hist_confidence: float = 0.3
    require_calibrated_interval: bool = True
    claim_gate: bool = True
    # v2.2b (second development iteration, scripts/23_v22_verifiers.py):
    #   abstain_rule "calibrated": a risk FLAG needs the full ACCEPT evidence (v2.2a)
    #                "no_history": a risk FLAG needs at least one earlier official record and Historical evidence;
    #                              only cases with no local history abstain (REVIEW)
    #   claim_max_risk: a claimed value is ACCEPTED only if its error risk is also <= tau_accept
    abstain_rule: str = "calibrated"
    claim_max_risk: bool = False
    active_agents: list = field(default_factory=lambda: list(AGENTS))

    def to_yaml(self, path, extra: dict | None = None):
        d = dict(self.__dict__)
        d.update(extra or {})
        path.write_text(yaml.safe_dump(d, sort_keys=False))


class EngineV22:
    version = "2.2"

    def __init__(self, risk_model: RiskModelV22, settings: V22Settings):
        self.risk_model, self.s = risk_model, settings

    def score_table(self, t: pd.DataFrame) -> pd.DataFrame:
        s = self.s
        risk = self.risk_model.predict_risk(t)
        veto = np.zeros(len(t), bool)
        for a in s.active_agents:
            veto |= t[f"crit_{a}"].fillna(False).astype(bool).to_numpy()
        suff = (t["c_historical"].fillna(0).to_numpy() >= s.min_hist_confidence) & (t["ood"].fillna(1).to_numpy() < 1.0)
        if s.require_calibrated_interval:
            suff &= t.get("interval_calibrated", pd.Series(1.0, index=t.index)).fillna(0).to_numpy() >= 0.5
        hw = t["warn_historical"].fillna(False).astype(bool).to_numpy() if s.claim_gate else np.zeros(len(t), bool)
        has_hist = (pd.to_numeric(t["in_n_prev"], errors="coerce").fillna(0).to_numpy() >= 1) & \
                   (t["c_historical"].fillna(0).to_numpy() >= s.min_hist_confidence)
        flag_ok = suff if getattr(s, "abstain_rule", "calibrated") == "calibrated" else has_hist
        claim = is_claim(t)
        z = candidate_position(t)
        dec = np.full(len(t), REVIEW, dtype=object)
        reason = np.full(len(t), "intermediate risk", dtype=object)
        # predictions
        p = ~claim
        dec[p & flag_ok & (risk >= s.tau_flag)] = FLAG
        reason[p & flag_ok & (risk >= s.tau_flag)] = "high estimated error risk"
        acc = p & suff & (risk <= s.tau_accept) & ~hw
        dec[acc] = ACCEPT
        reason[acc] = "low estimated error risk, sufficient evidence"
        reason[p & suff & (risk <= s.tau_accept) & hw] = "historical evidence warns (claim gate)"
        reason[p & ~suff & ~(flag_ok & (risk >= s.tau_flag))] = "insufficient evidence (abstain)"
        # claims
        cf = claim & (z > s.z_flag)
        dec[cf], reason[cf] = FLAG, "claimed value far outside the calibrated interval"
        ca = claim & (z <= 1) & ~hw & suff
        if getattr(s, "claim_max_risk", False):
            ca &= risk <= s.tau_accept
        dec[ca], reason[ca] = ACCEPT, "claimed value inside the calibrated interval, consistent with history"
        cr = claim & ~cf & ~ca
        reason[cr] = np.where(~suff[cr], "insufficient evidence (abstain)",
                              np.where(z[cr] > 1, "claimed value outside the calibrated interval",
                                       np.where(hw[cr], "historical evidence warns (claim gate)",
                                                "claimed value has an elevated error risk")))
        # Part A
        dec[veto], reason[veto] = FLAG, "agronomic contradiction (Part A veto)"
        return pd.DataFrame({"risk": risk, "candidate_z": z, "is_claim": claim, "veto": veto, "sufficient_evidence": suff,
                             "decision": dec, "decision_reason": reason}, index=t.index)

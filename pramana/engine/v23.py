"""PRAMANA v2.3 verification engine: model-prediction verification only (engine/v22.py is unchanged).

Root cause of the v2.2 failure (VERIFICATION_ROOT_CAUSE_REPORT.md): the risk model used rainfall availability as a
feature; a coefficient learned from 59 development cases made every rainfall-missing case look safer (mean risk
13.6% -> 4.7% when rainfall is removed from the same cases), and the ACCEPT threshold was a fixed probability.

v2.3 changes
* Risk features are weather-independent: history, interval and Historical-agent evidence available before the
  outcome is known. Missing rainfall therefore cannot lower the risk.
* Probabilities are Platt-calibrated on temporally later out-of-fold cases (separate from the training years).
* Thresholds come from a risk-coverage policy on out-of-fold development cases: tau_flag keeps false rejection
  <= 5%; tau_accept is the largest value whose false acceptance stays <= the target (default 40%).
* Evidence patterns with too few development cases to calibrate are not presented as a probability: the risk is
  labelled a "risk score". (Abstaining on them, option abstain_unsupported, was evaluated and not selected.)
* Claimed / submitted yields and Part A vetoes are decided exactly as in v2.2 (delegated to the frozen EngineV22).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from pramana.engine.v22 import features_v22, is_claim
from pramana.engine.verification_engine import ACCEPT, FLAG, REVIEW

WEATHER_FEATURES = ("rain_dep_pct", "rain_missing", "weather_stress")


def _b(s) -> np.ndarray:
    return s.astype(str).str.lower().isin(["true", "1", "1.0"]).to_numpy() if s.dtype == object else s.fillna(0).astype(bool).to_numpy()


def features_v23(t: pd.DataFrame, weather: bool = False) -> pd.DataFrame:
    """Inference-time features only (never the actual yield)."""
    x = features_v22(t)
    if not weather:
        x = x.drop(columns=list(WEATHER_FEATURES))
    ly = np.log(t["y_pred"].clip(lower=1e-6))
    x["dev_hist_expected"] = (ly - np.log(pd.to_numeric(t["hist_expected"], errors="coerce").clip(lower=1e-6))).abs()
    x["s_historical"] = pd.to_numeric(t["s_historical"], errors="coerce")
    x["c_historical"] = pd.to_numeric(t["c_historical"], errors="coerce")
    x["warn_historical"] = _b(t["warn_historical"]).astype(float)
    x["warn_crop_requirement"] = _b(t["warn_crop_requirement"]).astype(float)
    return x.replace([np.inf, -np.inf], np.nan)


def availability_pattern(t: pd.DataFrame) -> pd.Series:
    """Which evidence sources are present for the risk features (rainfall is not a risk input in v2.3)."""
    h3 = (pd.to_numeric(t["in_n_prev"], errors="coerce").fillna(0) >= 3)
    lag = pd.to_numeric(t["in_lag1_log_missing"], errors="coerce").fillna(1) == 0
    dist = pd.to_numeric(t["in_district_log_missing"], errors="coerce").fillna(1) == 0
    lab = [f"hist{a}|lag{b}|dist{c}" for a, b, c in zip(np.where(h3, "3+", "<3"), np.where(lag, "1", "0"), np.where(dist, "1", "0"))]
    return pd.Series(lab, index=t.index)


@dataclass
class RiskModelV23:
    """learner 'logistic' (C) or 'hgb'; target 'binary' (APE > 30% vs not, all cases) or 'three_class'."""
    learner: str = "logistic"
    target: str = "binary"
    C: float = 0.1
    weather: bool = False
    hgb_params: dict = field(default_factory=lambda: {"max_depth": 3, "learning_rate": 0.05, "max_iter": 200,
                                                      "l2_regularization": 1.0, "min_samples_leaf": 40})

    def _x(self, t):
        X = features_v23(t, self.weather).fillna(self.fill_)
        return np.hstack([X.to_numpy(float), self.enc_.transform(t[["in_crop"]].astype(str))])

    def fit(self, t: pd.DataFrame, ape, sample_weight=None) -> "RiskModelV23":
        ape = np.asarray(ape, float)
        y = np.where(ape <= 0.15, 0, np.where(ape > 0.30, 2, 1)) if self.target == "three_class" else (ape > 0.30).astype(int)
        X = features_v23(t, self.weather)
        self.columns_ = list(X.columns)
        self.fill_ = X.median().fillna(0.0).to_dict()
        self.enc_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(t[["in_crop"]].astype(str))
        Z = self._x(t)
        if self.learner == "hgb":
            self.clf_ = HistGradientBoostingClassifier(random_state=0, **self.hgb_params).fit(Z, y, sample_weight=sample_weight)
            self.scaler_ = None
        else:
            self.scaler_ = StandardScaler().fit(Z)
            self.clf_ = LogisticRegression(C=self.C, max_iter=5000).fit(self.scaler_.transform(Z), y, sample_weight=sample_weight)
        self.calibrator_ = None
        return self

    def raw_risk(self, t: pd.DataFrame) -> np.ndarray:
        Z = self._x(t)
        if self.scaler_ is not None:
            Z = self.scaler_.transform(Z)
        return self.clf_.predict_proba(Z)[:, -1]

    def calibrate(self, t: pd.DataFrame, ape) -> "RiskModelV23":
        """Platt (sigmoid) calibration on later, out-of-fold cases."""
        r = np.clip(self.raw_risk(t), 1e-6, 1 - 1e-6)
        self.calibrator_ = LogisticRegression(C=1e6).fit(np.log(r / (1 - r))[:, None], (np.asarray(ape) > 0.3).astype(int))
        return self

    def predict_risk(self, t: pd.DataFrame) -> np.ndarray:
        r = self.raw_risk(t)
        if self.calibrator_ is None:
            return r
        r = np.clip(r, 1e-6, 1 - 1e-6)
        return self.calibrator_.predict_proba(np.log(r / (1 - r))[:, None])[:, 1]

    def coefficients(self) -> dict:
        if self.learner != "logistic":
            return {}
        names = self.columns_ + [f"crop={c}" for c in self.enc_.categories_[0]]
        return {"intercept": float(self.clf_.intercept_[-1]), **{n: float(v) for n, v in zip(names, self.clf_.coef_[-1])}}


@dataclass
class V23Settings:
    tau_accept: float
    tau_flag: float
    supported_patterns: list
    target_false_acceptance: float = 0.40
    min_hist_confidence: float = 0.3
    # V6 option: abstain (REVIEW) for evidence patterns without enough calibration data. NOT selected on development
    # data (cost 3.6 points of coverage, scripts/33); unsupported patterns are only labelled as "risk score".
    abstain_unsupported: bool = False


class EngineV23:
    """Model predictions: v2.3 policy. Claims and Part A vetoes: the frozen v2.2 engine, unchanged."""
    version = "2.3"

    def __init__(self, risk_model: RiskModelV23, settings: V23Settings, engine_v22):
        self.risk_model, self.s, self.v22 = risk_model, settings, engine_v22

    def score_table(self, t: pd.DataFrame) -> pd.DataFrame:
        base = self.v22.score_table(t)                          # claims, vetoes and v2.2 fields exactly as before
        s = self.s
        claim = base["is_claim"].to_numpy()
        # Release fix: a submitted value that happens to equal the model prediction is still a SUBMITTED value.
        # The pipeline passes candidate_is_claim; v2.2 infers claims only from candidate != prediction.
        explicit = (_b(t["candidate_is_claim"]) if "candidate_is_claim" in t else np.zeros(len(t), bool))
        claim_eq = explicit & ~claim
        veto = base["veto"].to_numpy()
        risk = self.risk_model.predict_risk(t)
        pattern = availability_pattern(t).to_numpy()
        supported = np.isin(pattern, s.supported_patterns)
        gate = supported if getattr(s, "abstain_unsupported", False) else np.ones(len(t), bool)
        n_prev = pd.to_numeric(t["in_n_prev"], errors="coerce").fillna(0).to_numpy()
        c_hist = t["c_historical"].fillna(0).to_numpy()
        ood = t["ood"].fillna(1).to_numpy()
        calibrated_iv = t.get("interval_calibrated", pd.Series(1.0, index=t.index)).fillna(0).to_numpy() >= 0.5
        has_hist = (n_prev >= 1) & (c_hist >= s.min_hist_confidence)
        sufficient = has_hist & (ood < 1.0) & calibrated_iv
        hw = _b(t["warn_historical"])
        dec = np.full(len(t), REVIEW, dtype=object)
        reason = np.full(len(t), "intermediate estimated risk", dtype=object)
        p = ~claim
        fl = p & has_hist & gate & (risk >= s.tau_flag)
        dec[fl], reason[fl] = FLAG, "high estimated risk of a > 30% error"
        ac = p & sufficient & gate & (risk <= s.tau_accept) & ~hw
        dec[ac], reason[ac] = ACCEPT, "low estimated risk, sufficient evidence"
        reason[p & ~fl & ~ac & sufficient & gate & (risk <= s.tau_accept) & hw] = "historical evidence warns"
        reason[p & ~fl & ~ac & ~gate] = "evidence pattern not supported by calibration data (abstain)"
        reason[p & ~fl & ~ac & gate & ~sufficient] = "insufficient evidence (abstain)"
        # claims: unchanged v2.2 decision
        dec[claim], reason[claim] = base["decision"].to_numpy()[claim], base["decision_reason"].to_numpy()[claim]
        # submitted value equal to the prediction (candidate_z = 0): the documented v2.2 claim rule
        # (inside the interval -> ACCEPT if claim risk <= v2.2 tau_accept, sufficient evidence, no Historical warning)
        if claim_eq.any():
            s22 = self.v22.s
            ok = claim_eq & base["sufficient_evidence"].to_numpy() & ~hw & (base["risk"].to_numpy() <= s22.tau_accept)
            dec[claim_eq] = REVIEW
            reason[claim_eq] = np.where(~base["sufficient_evidence"].to_numpy()[claim_eq], "insufficient evidence (abstain)",
                                        np.where(hw[claim_eq], "historical evidence warns (claim gate)",
                                                 "claimed value has an elevated error risk"))
            dec[ok], reason[ok] = ACCEPT, "claimed value inside the calibrated interval, consistent with history"
        claim = claim | claim_eq
        # Part A vetoes (identical to v2.2)
        dec[veto], reason[veto] = FLAG, "agronomic contradiction (Part A veto)"
        out = base.copy()
        out["risk_v22"] = base["risk"]
        out["risk"] = np.where(claim, base["risk"], risk)
        out["is_claim"] = claim
        # Release fix: the inherited risk model was trained on MODEL-PREDICTION errors; no claim-specific calibration
        # exists, so for submitted values the risk is a plausibility score, never a calibrated probability.
        out["risk_is_calibrated_probability"] = np.where(claim, False, supported)
        out["risk_type"] = np.where(claim, "claim plausibility score (not a calibrated probability)",
                                    np.where(supported, "calibrated probability of a > 30% prediction error",
                                             "risk score (evidence pattern without calibration data)"))
        out["evidence_pattern"] = pattern
        out["sufficient_evidence"] = np.where(claim, base["sufficient_evidence"], sufficient)
        out["decision"], out["decision_reason"] = dec, reason
        return out

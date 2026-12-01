"""Verifier definitions V0-V8 shared by the OOF comparison (scripts/09) and the benchmark evaluation (scripts/10).

Each verifier maps an agent table (Pramana.agent_table output) to a risk score (higher = more likely an
unreliable prediction). Thresholds are always derived from rolling-origin OOF cases (2004-2011) and frozen
in a VerifierBundle; the benchmark evaluation only applies them.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import IsolationForest

from pramana import config as C
from pramana.engine import EngineSettings, VerificationEngine
from pramana.engine.v2 import EvidenceRiskModel, FusionModel, raw_features

NAMES = {"V0": "V0 no verification", "V1": "V1 v1 weighted ACS", "V2": "V2 historical only", "V3": "V3 conformal only",
         "V4": "V4 rules only", "V5": "V5 historical + uncertainty (confidence-aware ACS)", "V6": "V6 learned fusion (logistic)",
         "V7": "V7 monolithic single verifier (logistic, raw evidence)", "V8": "V8 isolation forest",
         "V9": "PRAMANA v2.1 final (V7 + historical claim gate)"}
AGENT_LIST = ["historical", "crop_requirement", "weather", "soil"]


def v1_engine(active=None) -> VerificationEngine:
    cal = yaml.safe_load((C.MODELS_DIR / "engine_calibrated.yaml").read_text())
    s = EngineSettings.from_config(accept_threshold=cal["accept_threshold"], flag_threshold=cal["flag_threshold"])
    if active is not None:
        s.active_agents = list(active)
    return VerificationEngine(s)


def column_risk(key: str, t: pd.DataFrame) -> np.ndarray:
    if key == "V0":
        return np.zeros(len(t))
    if key == "V2":
        return (1 - t["s_historical"]).fillna(0.5).to_numpy()
    if key == "V3":
        return t["rel_width"].to_numpy(dtype=float)
    if key == "V4":
        return (10 * t["n_critical"] + t["n_warning"]).to_numpy(dtype=float)
    if key == "V5":
        hist = t["c_historical"] * t["s_historical"].fillna(0.5) + (1 - t["c_historical"]) * 0.5
        return (1 - hist + 0.1 * t["u_model"] + 0.1 * np.clip((t["ood"] - 0.9) / 0.09, 0, 1)).to_numpy(dtype=float)
    raise KeyError(key)


def vetoes(t: pd.DataFrame, active=None) -> np.ndarray:
    v = np.zeros(len(t), bool)
    for a in (active or AGENT_LIST):
        v |= t[f"crit_{a}"].fillna(False).astype(bool).to_numpy()
    return v


def sufficient_evidence(t: pd.DataFrame) -> np.ndarray:
    return (t["c_historical"].fillna(0).to_numpy() >= 0.3) & (t["ood"].fillna(1).to_numpy() < 1.0)


@dataclass
class VerifierBundle:
    models: dict = field(default_factory=dict)        # key -> fitted model (V6, V7, V8)
    norm: dict = field(default_factory=dict)          # key -> (min, max) of LOYO OOF risks
    thresholds: dict = field(default_factory=dict)    # key -> (tau_flag, tau_accept) on the normalised scale
    iso_fill: dict = field(default_factory=dict)

    def risk(self, key: str, t: pd.DataFrame) -> np.ndarray:
        if key in ("V0", "V2", "V3", "V4", "V5"):
            return column_risk(key, t)
        if key == "V1":
            return 1 - v1_engine().score_table(t)["acs"].to_numpy()
        if key in ("V6", "V7"):
            return self.models[key].predict_risk(t)
        if key == "V8":
            X = raw_features(t).fillna(self.iso_fill)
            return -self.models[key].score_samples(X)
        raise KeyError(key)

    def decide(self, key: str, t: pd.DataFrame, active=None) -> tuple[np.ndarray, np.ndarray]:
        """Return (risk on the normalised scale, decision). V1 uses its own v1 engine decisions."""
        if key == "V0":
            return np.zeros(len(t)), np.full(len(t), "ACCEPT", dtype=object)
        if key == "V1":
            sc = v1_engine(active).score_table(t)
            return 1 - sc["acs"].to_numpy(), sc["decision"].to_numpy()
        if key == "V9":
            rr, dec = self.decide("V7", t, active)
            if active is None or "historical" in active:
                hw = t["warn_historical"].fillna(False).astype(bool).to_numpy()
                dec = np.where((dec == "ACCEPT") & hw, "REVIEW", dec)
            return rr, dec
        lo, hi = self.norm[key]
        r = self.risk(key, t)
        rr = r if key in ("V6", "V7") else (r - lo) / (hi - lo + 1e-12)
        tf, ta = self.thresholds[key]
        ta = -1.0 if ta is None else ta
        veto = vetoes(t, active)
        dec = np.where(veto | (rr >= tf), "FLAG", np.where((rr <= ta) & sufficient_evidence(t), "ACCEPT", "REVIEW"))
        return rr, dec


def fit_isolation(t: pd.DataFrame):
    X = raw_features(t)
    fill = X.median().to_dict()
    return IsolationForest(random_state=0, n_estimators=300).fit(X.fillna(fill)), fill


__all__ = ["NAMES", "VerifierBundle", "column_risk", "vetoes", "sufficient_evidence", "fit_isolation", "v1_engine",
           "EvidenceRiskModel", "FusionModel"]

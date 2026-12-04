"""PRAMANA v2.3 verification engine: regression tests (model-prediction verification; claims unchanged)."""
import numpy as np
import pandas as pd
import pytest

from pramana import config as C
from pramana.engine.v23 import EngineV23, V23Settings, availability_pattern, features_v23

V23 = C.MODELS_DIR / "pramana_v23.joblib"
T = C.REPORTS / "tables"


@pytest.fixture(scope="module")
def pr23():
    if not V23.exists():
        pytest.skip("run scripts/34_v23_freeze.py first")
    from pramana.serialization import load_model
    return load_model(V23)


@pytest.fixture(scope="module")
def dev():
    d = pd.read_csv(T / "v22" / "oof_cases.csv.gz", low_memory=False)
    d["y_model"] = np.sqrt(d["y_lo"] * d["y_hi"])
    return d


@pytest.fixture(scope="module")
def final():
    p = T / "v22_final"
    return {k: pd.read_csv(p / f"cases_{k}.csv.gz", low_memory=False) for k in ("pred", "claims", "errors", "nohist")}


# ------------------------------------------------------------------ synthetic boundary tests
class _Risk:
    def __init__(self, r):
        self.r = np.asarray(r, float)

    def predict_risk(self, t):
        return self.r


class _V22:
    """minimal stand-in for EngineV22: model predictions, no veto unless crit set"""
    def score_table(self, t):
        veto = np.zeros(len(t), bool)
        for a in ("historical", "crop_requirement", "weather", "soil"):
            veto |= t[f"crit_{a}"].astype(bool).to_numpy()
        claim = np.abs(np.log(t["y_pred"] / t["y_model"])) > 1e-9
        return pd.DataFrame({"risk": 0.0, "candidate_z": 0.0, "is_claim": claim, "veto": veto, "sufficient_evidence": True,
                             "decision": np.where(claim, "ACCEPT", "REVIEW"), "decision_reason": "v22"}, index=t.index)


def _t(n, **kw):
    base = {"y_pred": 2.0, "y_model": 2.0, "y_lo": 1.6, "y_hi": 2.5, "c_historical": 1.0, "ood": 0.5, "interval_calibrated": 1.0,
            "in_n_prev": 5, "in_lag1_log_missing": 0, "in_district_log_missing": 0, "warn_historical": False}
    t = pd.DataFrame([dict(base) for _ in range(n)])
    for a in ("historical", "crop_requirement", "weather", "soil"):
        t[f"crit_{a}"] = False
    for k, v in kw.items():
        t[k] = v
    return t


S = V23Settings(tau_accept=0.19, tau_flag=0.27, supported_patterns=["hist3+|lag1|dist1"])


def test_threshold_boundaries_low_intermediate_high():
    out = EngineV23(_Risk([0.19, 0.1901, 0.2699, 0.27]), S, _V22()).score_table(_t(4))
    assert out["decision"].tolist() == ["ACCEPT", "REVIEW", "REVIEW", "FLAG"]


def test_critical_veto_flags_even_at_low_risk():
    assert EngineV23(_Risk([0.0]), S, _V22()).score_table(_t(1, crit_crop_requirement=True))["decision"].iloc[0] == "FLAG"


def test_missing_history_abstains():
    t = _t(2, in_n_prev=0, c_historical=0.0, interval_calibrated=0.0, ood=1.0, in_lag1_log_missing=1)
    out = EngineV23(_Risk([0.9, 0.01]), S, _V22()).score_table(t)
    assert out["decision"].tolist() == ["REVIEW", "REVIEW"]


def test_unsupported_pattern_is_labelled_not_gated():
    t = _t(2, in_district_log_missing=1)
    out = EngineV23(_Risk([0.05, 0.9]), S, _V22()).score_table(t)
    assert out["decision"].tolist() == ["ACCEPT", "FLAG"]                 # selected V3: no gating
    assert not out["risk_is_calibrated_probability"].any()
    gated = V23Settings(tau_accept=0.19, tau_flag=0.27, supported_patterns=["hist3+|lag1|dist1"], abstain_unsupported=True)
    assert EngineV23(_Risk([0.05, 0.9]), gated, _V22()).score_table(t)["decision"].tolist() == ["REVIEW", "REVIEW"]


def test_complete_evidence_pattern_is_a_calibrated_probability():
    out = EngineV23(_Risk([0.05]), S, _V22()).score_table(_t(1))
    assert out["evidence_pattern"].iloc[0] == "hist3+|lag1|dist1" and out["risk_is_calibrated_probability"].iloc[0]


def test_claims_are_passed_through_from_v22():
    t = _t(1, y_pred=3.0)
    out = EngineV23(_Risk([0.99]), S, _V22()).score_table(t)
    assert out["decision"].iloc[0] == "ACCEPT" and out["decision_reason"].iloc[0] == "v22"


# ------------------------------------------------------------------ frozen system
def test_features_never_use_the_actual_yield(dev):
    x1 = features_v23(dev.head(50))
    d2 = dev.head(50).copy()
    d2["yield_t_ha"] = d2["yield_t_ha"] * 3
    d2["ape"] = 0.0
    assert x1.equals(features_v23(d2))
    assert not {"yield_t_ha", "ape"} & set(x1.columns)


def test_systematically_missing_rainfall_does_not_change_risk(pr23, dev):
    t = dev[dev["in_rain_dep_pct"].notna()].head(300)
    r1 = pr23.engine_v23.risk_model.predict_risk(t)
    t2 = t.copy()
    t2["in_rain_dep_pct"], t2["weather_stress"] = np.nan, np.nan
    assert np.allclose(r1, pr23.engine_v23.risk_model.predict_risk(t2))
    # ... while the v2.2 risk falls (the failure being fixed)
    assert pr23.engine_v22.risk_model.predict_risk(t2).mean() < 0.6 * pr23.engine_v22.risk_model.predict_risk(t).mean()


def test_risk_is_an_unconditional_probability(pr23, dev):
    r = pr23.engine_v23.risk_model.predict_risk(dev[dev.year >= 2014])
    ev = (dev[dev.year >= 2014]["ape"] > 0.3).mean()
    assert 0 <= r.min() and r.max() <= 1 and abs(r.mean() - ev) < 0.03


def test_thresholds_ordered(pr23):
    s = pr23.engine_v23.s
    assert 0 < s.tau_accept < s.tau_flag < 1 and not getattr(s, "abstain_unsupported", False)


def test_prediction_model_unchanged(pr23):
    from pramana.serialization import load_model
    pr22 = load_model(C.MODELS_DIR / "pramana_v22.joblib")
    d = pd.read_csv(C.ROOT / "data" / "processed" / "panel_v22_dev_1997_2017.csv.gz").query("year >= 2015")
    a, b = pr22.candidates(d), pr23.candidates(d)
    assert np.array_equal(a[["y_pred", "y_lo", "y_hi"]].to_numpy(), b[["y_pred", "y_lo", "y_hi"]].to_numpy())


def test_claim_verification_preserved(pr23, final):
    for k in ("claims", "errors", "nohist"):
        t = final[k]
        assert (pr23.engine_v23.score_table(t)["decision"].to_numpy() == t["v22_decision"].to_numpy()).all(), k


def test_no_history_cases_never_flagged_without_veto(pr23, final):
    out = pr23.engine_v23.score_table(final["nohist"])
    assert ((out["decision"] != "FLAG") | out["veto"]).all()


def test_api_single_case_uses_v23(pr23):
    out = pr23.verify_case({"crop": "Rice", "state": "Punjab", "season": "Kharif", "year": 2014})
    assert out["v2"]["engine_version"] == "2.3" and "risk_is_calibrated_probability" in out["v2"]
    claim = pr23.verify_case({"crop": "Wheat", "state": "Punjab", "season": "Rabi", "year": 2013, "candidate_yield": 45.0})
    assert claim["decision"] == "FLAG"


def test_availability_pattern_labels():
    t = _t(3, in_n_prev=[5, 2, 5], in_lag1_log_missing=[0, 0, 1], in_district_log_missing=[0, 1, 0])
    assert availability_pattern(t).tolist() == ["hist3+|lag1|dist1", "hist<3|lag1|dist0", "hist3+|lag0|dist1"]

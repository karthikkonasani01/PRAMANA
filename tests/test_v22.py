"""PRAMANA v2.2: panel integrity, verified-input configuration, decision boundaries, missing data, risk calibration."""
import math

import numpy as np
import pandas as pd
import pytest

from pramana import config as C
from pramana.data.panel import NASA_COLS, SOIL_COLS, mask_unverified
from pramana.engine.v22 import EngineV22, V22Settings, candidate_position

PANEL = C.ROOT / "data" / "processed" / "panel_v22_dev_1997_2017.csv.gz"
V22 = C.MODELS_DIR / "pramana_v22.joblib"
if not V22.exists():  # the final v2.3 model contains the same v2.2 predictor and claim check
    V22 = C.MODELS_DIR / "pramana_v23.joblib"
KEYS = ["state", "crop", "season", "year"]


@pytest.fixture(scope="module")
def panel():
    if not PANEL.exists():
        pytest.skip("run the v2.2 panel build first")
    return pd.read_csv(PANEL)


@pytest.fixture(scope="module")
def pr22():
    if not V22.exists():
        pytest.skip("run scripts/25_v22_freeze.py first")
    from pramana.serialization import load_model
    return load_model(V22)


# ------------------------------------------------------------------ data
def test_dev_panel_never_contains_final_test_years(panel):
    assert panel["year"].max() == 2017


def test_panel_reproduces_v21_history_features(panel):
    d = pd.read_csv(C.INTEGRATED)
    m = panel.merge(d[KEYS + ["mean3_log", "lag1_log", "district_log", "yield_t_ha"]], on=KEYS, suffixes=("", "_v21"))
    assert len(m) == len(d)
    for c in ("mean3_log", "lag1_log", "district_log", "yield_t_ha"):
        assert np.allclose(m[c], m[c + "_v21"], equal_nan=True), c


def test_history_uses_earlier_years_only(panel):
    g = panel.sort_values("year").groupby(["crop", "state", "season"])
    for _, s in list(g)[:60]:
        ly = np.log(s["yield_t_ha"].to_numpy())
        for i in range(1, len(s)):
            if s["lag1_log_missing"].iloc[i] == 0 and s["year"].iloc[i] - s["year"].iloc[i - 1] <= 3:
                assert math.isclose(s["lag1_log"].iloc[i], ly[i - 1], rel_tol=1e-9)


def test_missing_rain_is_flagged_not_filled(panel):
    m = panel["rain_dep_pct"].isna()
    assert (panel.loc[m, "rain_missing"] == 1).all() and (panel.loc[~m, "rain_missing"] == 0).all()
    rb17 = panel[(panel.year == 2017) & (panel.window == "RB")]
    assert rb17["rain_season_mm"].isna().all()


def test_mask_unverified_removes_nasa_and_soilgrids(panel):
    m = mask_unverified(panel)
    assert m[[c for c in NASA_COLS + SOIL_COLS if c in m]].isna().all().all()
    assert m["rain_season_mm"].notna().sum() == panel["rain_season_mm"].notna().sum()


# ------------------------------------------------------------------ engine boundaries
class _R:
    def __init__(self, r):
        self.r = np.asarray(r, float)

    def predict_risk(self, t):
        return self.r


def _table(n, **kw):
    base = {"y_pred": 2.0, "y_model": 2.0, "y_lo": 1.6, "y_hi": 2.5, "c_historical": 1.0, "ood": 0.5,
            "interval_calibrated": 1.0, "in_n_prev": 5, "warn_historical": False}
    t = pd.DataFrame([dict(base) for _ in range(n)])
    for a in ("historical", "crop_requirement", "weather", "soil"):
        t[f"crit_{a}"] = False
    for k, v in kw.items():
        t[k] = v
    return t


S = V22Settings(tau_accept=0.13, tau_flag=0.25, z_flag=2.4, abstain_rule="no_history", claim_max_risk=True)


def test_prediction_boundaries():
    t = _table(4)
    dec = EngineV22(_R([0.13, 0.1301, 0.2499, 0.25]), S).score_table(t)["decision"].tolist()
    assert dec == ["ACCEPT", "REVIEW", "REVIEW", "FLAG"]


def test_part_a_veto_always_flags():
    t = _table(1, crit_soil=True)
    assert EngineV22(_R([0.0]), S).score_table(t)["decision"].iloc[0] == "FLAG"


def test_no_history_abstains_even_at_high_risk():
    t = _table(2, in_n_prev=0, c_historical=0.0, interval_calibrated=0.0, ood=1.0)
    out = EngineV22(_R([0.99, 0.01]), S).score_table(t)
    assert out["decision"].tolist() == ["REVIEW", "REVIEW"]
    assert out["decision_reason"].str.contains("insufficient evidence").all()


def test_limited_history_can_flag_but_not_accept():
    t = _table(2, in_n_prev=2, interval_calibrated=0.0)
    assert EngineV22(_R([0.9, 0.01]), S).score_table(t)["decision"].tolist() == ["FLAG", "REVIEW"]


def test_claim_boundaries():
    half = math.log(2.5 / 2.0)
    claims = [2.0 * math.exp(half * z) for z in (0.5, 1.0, 1.01, 2.4, 2.41)]
    t = _table(5, y_pred=claims)
    z = candidate_position(t)
    assert np.allclose(z, [0.5, 1.0, 1.01, 2.4, 2.41], atol=1e-9)
    dec = EngineV22(_R([0.05] * 5), S).score_table(t)["decision"].tolist()
    assert dec == ["ACCEPT", "ACCEPT", "REVIEW", "REVIEW", "FLAG"]


def test_claim_with_elevated_risk_or_history_warning_is_not_accepted():
    t = _table(2, y_pred=[2.1, 2.1], warn_historical=[False, True])
    assert EngineV22(_R([0.5, 0.05]), S).score_table(t)["decision"].tolist() == ["REVIEW", "REVIEW"]


# ------------------------------------------------------------------ frozen system
def test_frozen_risk_is_an_unconditional_probability(pr22):
    oof = pd.read_csv(C.REPORTS / "tables" / "v22" / "oof_cases.csv.gz", low_memory=False)
    r = pr22.engine_v22.risk_model.predict_risk(oof)
    assert abs(r.mean() - (oof["ape"] > 0.3).mean()) < 0.02
    assert pr22.engine_v22.s.tau_accept < pr22.engine_v22.s.tau_flag


def test_v22_uses_no_unverified_inputs(pr22):
    ref = pr22.reference_
    assert ref[[c for c in NASA_COLS + SOIL_COLS if c in ref]].isna().all().all()
    assert pr22.model.config["groups"] == ("hist",)


def test_missing_weather_is_never_filled_with_averages(pr22):
    case = pr22.complete_case({"crop": "Rice", "state": "Punjab", "season": "Kharif", "year": 2019})
    assert np.isnan(case["rain_season_mm"]) and case["input_provenance"]["rain_season_mm"] == "missing"
    assert case["input_provenance"]["mean3_log"] == "computed from earlier official yields"


def test_unseen_combination_abstains(pr22):
    out = pr22.verify_case({"crop": "Maize", "state": "Goa", "season": "Kharif", "year": 2016})
    assert out["decision"] == "REVIEW" and "insufficient evidence" in out["v2"]["decision_reason"]
    assert any("not a calibrated" in m for m in out["missing_evidence"])


def test_interval_quantile_covers_its_pool(pr22):
    ya = pr22.yield_agent
    assert ya.mode_ == "normalized" and ya.val_coverage_cal_ >= 0.80 and ya.pool_years_ == [2013, 2014, 2015, 2016, 2017]


def test_heat_check_is_advisory(pr22):
    ag = pr22.agents["crop_requirement"]
    rep = ag.check({"crop": "Wheat", "state": "Punjab", "season": "Rabi", "window": "RB", "year": 2014, "tmax": 45.0,
                    "y_pred": 4.5, "n_prev": 5})
    heat = [e for e in rep.evidence if e.check == "terminal_heat"]
    assert heat and heat[0].severity == "INFO" and heat[0].weight == 0.0


def test_stressful_season_is_not_evidence_against_the_prediction(pr22):
    from pramana.agents.base import WARNING
    w = pr22.agents["weather"]
    rep = w.check({"crop": "Sorghum", "state": "Uttar Pradesh", "season": "Kharif", "window": "KH", "year": 2014,
                   "rain_season_mm": 400.0, "rain_normal_mm": 800.0, "rain_normal_sd": 150.0, "rain_dep_pct": -50.0,
                   "y_pred": 1.0, "y_model": 1.0, "y_cf_normal": 1.0})
    resp = [e for e in rep.evidence if e.check == "weather_response"]
    assert resp and resp[0].severity != WARNING and resp[0].score == 1.0

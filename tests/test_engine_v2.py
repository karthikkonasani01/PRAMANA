"""PRAMANA v2 engine: decision rules, claim gate, vetoes, minimum evidence, calibration provenance."""
import hashlib
import json
import math

import numpy as np
import pandas as pd
import pytest
import yaml

from pramana import config as C
from pramana.engine.v2 import TwoPartEngine, V2Settings
from pramana.evaluation.entry_errors import TYPES, corrupt
from pramana.models.forecasters import NaiveForecaster, refill_history

CASE = dict(crop="Wheat", state="Punjab", season="Rabi", year=2013)


class ConstRisk:
    def __init__(self, r):
        self.r = r

    def predict_risk(self, t):
        return np.full(len(t), self.r)


def table(**over):
    row = {"c_historical": 1.0, "ood": 0.5, "warn_historical": False}
    for a in ("historical", "crop_requirement", "weather", "soil"):
        row[f"crit_{a}"] = False
        row.setdefault(f"warn_{a}", False)
    row.update(over)
    return pd.DataFrame([row])


S = V2Settings(tau_accept=0.13, tau_flag=0.40, claim_gate=True)


@pytest.mark.parametrize("risk,expected", [(0.05, "ACCEPT"), (0.13, "ACCEPT"), (0.2, "REVIEW"), (0.399, "REVIEW"), (0.40, "FLAG"), (0.9, "FLAG")])
def test_three_way_decision_boundaries(risk, expected):
    assert TwoPartEngine(ConstRisk(risk), S).score_table(table())["decision"].iloc[0] == expected


def test_part_a_veto_flags_even_a_low_risk_case():
    assert TwoPartEngine(ConstRisk(0.01), S).score_table(table(crit_weather=True))["decision"].iloc[0] == "FLAG"


def test_claim_gate_blocks_acceptance_but_does_not_flag():
    out = TwoPartEngine(ConstRisk(0.01), S).score_table(table(warn_historical=True)).iloc[0]
    assert out["decision"] == "REVIEW" and "claim gate" in out["decision_reason"]


def test_missing_history_or_unseen_combination_is_never_accepted():
    eng = TwoPartEngine(ConstRisk(0.01), S)
    assert eng.score_table(table(c_historical=0.0))["decision"].iloc[0] == "REVIEW"
    assert eng.score_table(table(ood=1.0))["decision"].iloc[0] == "REVIEW"


def test_higher_risk_never_gives_a_more_accepting_decision():
    rank = {"ACCEPT": 0, "REVIEW": 1, "FLAG": 2}
    decs = [rank[TwoPartEngine(ConstRisk(r), S).score_table(table())["decision"].iloc[0]] for r in np.linspace(0, 1, 41)]
    assert decs == sorted(decs)


def test_deployed_thresholds_come_from_oof_calibration(pr2):
    cfg = yaml.safe_load((C.MODELS_DIR / "engine_v2.yaml").read_text())
    assert "2004-2011" in cfg["calibrated_on"]
    assert pr2.engine_v2.s.tau_flag == pytest.approx(cfg["tau_flag"])
    assert pr2.engine_v2.s.tau_accept == pytest.approx(cfg["tau_accept"])
    assert pr2.engine_v2.s.tau_accept < pr2.engine_v2.s.tau_flag          # a real REVIEW band
    assert pr2.engine_v2.s.claim_gate is True


def test_v2_api_level_decisions_cover_all_three_outcomes(pr2):
    good = pr2.verify_case(dict(CASE))
    assert good["decision"] in ("ACCEPT", "REVIEW", "FLAG")
    tenfold = pr2.verify_case(dict(CASE, candidate_yield=10 * good["model_prediction_t_ha"]))
    assert tenfold["v2"]["decision"] == "FLAG"


def test_benchmark_file_is_the_frozen_one():
    info = json.loads((C.ROOT / "data" / "benchmark" / "FROZEN.json").read_text())
    sha = hashlib.sha256((C.ROOT / "data" / "benchmark" / "independent_benchmark.csv").read_bytes()).hexdigest()
    assert sha == info["sha256"]


def test_entry_error_typology_moves_the_value_materially(data):
    rng = np.random.default_rng(0)
    by_key = data.set_index(["state", "season", "year", "crop"])["yield_t_ha"]
    r = data[(data.state == "Punjab") & (data.crop == "Wheat")].iloc[5]
    for t in TYPES:
        v = corrupt(r, t, by_key, rng)
        assert v is None or abs(math.log(v / r["yield_t_ha"])) > math.log(1.3)
    assert corrupt(r, "quintal_as_tonne_x10", by_key, rng) == pytest.approx(10 * r["yield_t_ha"])


def test_naive_forecasters_use_history_columns_only(data):
    te = data[data.split == "test"]
    assert np.allclose(NaiveForecaster("persistence").fit(te).predict(te), np.exp(te.lag1_log))
    assert np.allclose(NaiveForecaster("mean3").fit(te).predict(te), np.exp(te.mean3_log))


def test_history_fallback_is_refilled_from_the_fold_training_rows(data):
    d = data[data.year <= 2006]
    mask = d.year <= 2003
    r = refill_history(d, mask)
    no_hist = r[(r.mean3_log_missing == 1)]
    crop_mean = np.log(d.loc[mask, "yield_t_ha"]).groupby(d.loc[mask, "crop"]).mean()
    assert np.allclose(no_hist["mean3_log"], no_hist["crop"].map(crop_mean))

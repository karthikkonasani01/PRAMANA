"""End-to-end behaviour of the agents on real and deliberately broken cases (uses the trained model)."""
import pytest

from conftest import flags_of, severities_of

PUNJAB_RICE = {"crop": "Rice", "state": "Punjab", "season": "Kharif", "year": 2012}


def test_normal_case_is_not_flagged(pr):
    # ACCEPT with the pinned library versions (requirements-lock.txt). The ACCEPT threshold is the least stable
    # quantity in the system, so with other versions this case can land just below it, in REVIEW.
    res = pr.verify_case(PUNJAB_RICE)
    assert res["decision"] in {"ACCEPT", "REVIEW"}
    assert not res["vetoes"]
    assert res["agronomic_consistency_score"] >= pr.engine.s.flag_threshold


def test_same_inputs_give_the_same_answer(pr):
    a, b = pr.verify_case(PUNJAB_RICE), pr.verify_case(PUNJAB_RICE)
    a.pop("timings_ms"); b.pop("timings_ms")          # wall-clock timings are the only thing allowed to differ
    assert a == b


def test_unit_error_is_flagged_by_history_and_crop_ceiling(pr):
    res = pr.verify_case({"crop": "Wheat", "state": "Punjab", "season": "Rabi", "year": 2013, "candidate_yield": 44.8})
    assert res["decision"] == "FLAG"
    assert {"OUTSIDE_HISTORICAL_ENVELOPE", "ABOVE_CROP_YIELD_CEILING"} <= flags_of(res)


def test_tenfold_too_low_yield_is_not_accepted(pr):
    model = pr.verify_case(PUNJAB_RICE)["model_prediction_t_ha"]
    res = pr.verify_case({**PUNJAB_RICE, "candidate_yield": model / 10})
    assert res["decision"] == "FLAG"


def test_wheat_declared_in_kharif(pr):
    res = pr.verify_case({"crop": "Wheat", "state": "Punjab", "season": "Kharif", "year": 2013})
    assert res["decision"] == "FLAG"
    assert "SEASON_MISMATCH" in flags_of(res)
    assert "CRITICAL" in severities_of(res, "crop_requirement")


def test_physically_impossible_weather_is_critical(pr):
    res = pr.verify_case({**PUNJAB_RICE, "t2m": 30.0, "tmax": 22.0})
    assert res["decision"] == "FLAG"
    assert "IMPOSSIBLE_WEATHER_INPUT" in flags_of(res)


@pytest.mark.parametrize("field,value", [("soil_ph", 10.8), ("soil_oc_pct", -0.4)])
def test_impossible_soil_test_is_critical(pr, field, value):
    res = pr.verify_case({"crop": "Potato", "state": "Uttar Pradesh", "season": "Rabi", "year": 2013,
                          field: value, "soil_source": "field_test"})
    assert res["decision"] == "FLAG"
    assert "CRITICAL" in severities_of(res, "soil")


def test_field_soil_test_gets_more_confidence_than_state_average(pr):
    base = {"crop": "Potato", "state": "Uttar Pradesh", "season": "Rabi", "year": 2013}
    avg = pr.verify_case(base)["agents"]["soil"]["confidence"]
    test = pr.verify_case({**base, "soil_source": "field_test"})["agents"]["soil"]["confidence"]
    assert test > avg


def test_bumper_claim_in_a_drought_is_not_accepted(pr):
    res = pr.verify_case({"crop": "Sorghum", "state": "Uttar Pradesh", "season": "Kharif", "year": 2014,
                          "candidate_yield": 1.6})
    assert res["decision"] != "ACCEPT"
    assert "WARNING" in severities_of(res, "weather")
    assert res["case"]["rain_dep_pct"] < -40


def test_above_ceiling_is_vetoed_even_without_history(pr):
    res = pr.verify_case({**PUNJAB_RICE, "candidate_yield": 9.0})
    assert res["decision"] == "FLAG"
    assert any("Crop Requirement" in v for v in res["vetoes"])


def test_every_decision_has_an_explanation_and_evidence(pr):
    res = pr.verify_case(PUNJAB_RICE)
    assert res["explanation"].startswith(res["decision"])
    for a in ["historical", "crop_requirement", "weather", "soil", "yield_prediction"]:
        assert res["agents"][a]["evidence"], a
        for e in res["agents"][a]["evidence"]:
            assert e["message"] and e["severity"] in {"OK", "INFO", "WARNING", "CRITICAL"}


DROUGHT = {"crop": "Sorghum", "state": "Uttar Pradesh", "season": "Kharif", "year": 2014}   # monsoon 45% below normal


def test_weather_explains_a_low_prediction_in_a_drought(pr):
    """Reconciliation: the Weather agent's drought evidence shifts the Historical agent's expectation."""
    with_fix = pr.verify_case(DROUGHT)
    old = pr.reconcile_strength
    try:
        pr.reconcile_strength = 0.0
        without = pr.verify_case(DROUGHT)
    finally:
        pr.reconcile_strength = old
    assert with_fix["agents"]["historical"]["extras"]["weather_effect_pct"] < 0
    assert with_fix["agronomic_consistency_score"] >= without["agronomic_consistency_score"]
    assert with_fix["decision"] != "FLAG"


def test_reconciliation_makes_a_bumper_claim_in_a_drought_more_suspicious(pr):
    claim = {**DROUGHT, "candidate_yield": 1.6}
    with_fix = pr.verify_case(claim)
    old = pr.reconcile_strength
    try:
        pr.reconcile_strength = 0.0
        without = pr.verify_case(claim)
    finally:
        pr.reconcile_strength = old
    assert with_fix["decision"] == "FLAG"
    assert with_fix["agronomic_consistency_score"] < without["agronomic_consistency_score"]


def test_no_reconciliation_in_a_normal_season(pr):
    res = pr.verify_case(PUNJAB_RICE)
    assert res["agents"]["historical"]["extras"]["weather_effect_pct"] == 0.0

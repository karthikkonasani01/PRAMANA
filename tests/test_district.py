"""District-level checks: record quality rules and the bottom-up expectation (no peeking at later years)."""
import numpy as np
import pandas as pd
import pytest

from pramana.data.district import bottom_up_from_group, diagnose, record_quality


def districts(yields: dict, crop="Maize", area=None):
    """yields: {district: {year: t/ha}} -> district table like load_district()."""
    rows = []
    for d, ys in yields.items():
        for y, v in ys.items():
            a = (area or {}).get(d, 1000.0)
            rows.append({"state": "S", "crop": crop, "season": "Kharif", "district": d, "year": y, "area_ha": a,
                         "production_t": a * v, "yield_t_ha": v, "ceiling": 10.0, "plausible_min": 0.2})
    return pd.DataFrame(rows)


def verdict(dist, year):
    q = record_quality(dist).set_index("year").loc[year]
    state_y = (dist[dist.year == year].production_t.sum() / dist[dist.year == year].area_ha.sum())
    return diagnose(q, state_y)


def test_carried_forward_yields_are_marked_as_estimates():
    d = districts({"A": {2010: 2.1, 2011: 2.4, 2012: 2.4}, "B": {2010: 1.9, 2011: 2.2, 2012: 2.2}})
    cat, why = verdict(d, 2012)
    assert cat == "record problem" and "repeats last year" in why


def test_one_factor_for_every_district_is_marked():
    d = districts({k: {2010: 1.5 + i / 10, 2011: 1.6 + i / 10, 2012: 3.0} for i, k in enumerate("ABCD")})
    cat, why = verdict(d, 2012)
    assert cat == "record problem" and "same yield" in why


def test_a_typing_error_in_one_district_is_caught():
    hist = {y: 2.0 + 0.02 * (y - 2005) for y in range(2005, 2012)}
    d = districts({"A": {**hist, 2012: 21.0}, "B": {**hist, 2012: 2.2}, "C": {**hist, 2012: 2.1}})
    cat, why = verdict(d, 2012)
    assert cat == "record problem" and "far above" in why


def test_a_drought_hitting_most_districts_is_a_real_event_not_an_error():
    hist = {y: 2.5 for y in range(2005, 2012)}
    d = districts({"A": {**hist, 2012: 0.4}, "B": {**hist, 2012: 1.5}, "C": {**hist, 2012: 1.6}, "D": {**hist, 2012: 1.4}})
    cat, _ = verdict(d, 2012)
    assert cat == "real season event"


def test_an_ordinary_year_is_consistent():
    rng = np.random.default_rng(0)
    d = districts({k: {y: 2.0 * float(np.exp(rng.normal(0, 0.05))) for y in range(2005, 2013)} for k in "ABCDE"})
    assert verdict(d, 2012)[0] == "consistent record"


def test_bottom_up_expectation_uses_only_earlier_years():
    hist = {y: 2.0 for y in range(2003, 2012)}
    d = districts({"A": {**hist, 2012: 2.0, 2013: 9.0}, "B": {**hist, 2012: 3.0, 2013: 0.5}}, area={"A": 3000, "B": 1000})
    e1 = bottom_up_from_group(d, 2012, last_year=2011)
    d2 = d.copy(); d2.loc[d2.year >= 2012, "yield_t_ha"] *= 5          # change the case year and later
    e2 = bottom_up_from_group(d2, 2012, last_year=2011)
    assert e1 is not None and e1[0] == pytest.approx(e2[0])
    assert e1[0] == pytest.approx(2.0, rel=0.02)


def test_historical_agent_district_history_stops_before_the_test_years(pr):
    last = max(int(g.year.max()) for g in pr.agents["historical"].district_.values())
    assert last <= 2011


def test_district_check_is_part_of_the_historical_evidence(pr):
    res = pr.verify_case({"crop": "Rice", "state": "Punjab", "season": "Kharif", "year": 2012})
    checks = {e["check"] for e in res["agents"]["historical"]["evidence"]}
    assert "district_consistency" in checks
    assert res["agents"]["historical"]["extras"]["district_n"] >= 10

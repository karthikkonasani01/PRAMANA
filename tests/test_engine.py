"""The rule-based verification engine: ACS formula, critical veto, corroboration rule, thresholds."""
import numpy as np
import pandas as pd
import pytest

from pramana.engine import AGENTS, EngineSettings, VerificationEngine

W = {"historical": 0.35, "crop_requirement": 0.25, "weather": 0.25, "soil": 0.15}


def settings(**kw):
    base = dict(weights=dict(W), lambda_model=0.10, lambda_ood=0.10, lambda_coverage=0.10, ood_ramp=(0.90, 0.99),
                accept_threshold=0.80, flag_threshold=0.55)
    base.update(kw)
    return EngineSettings(**base)


def row(**kw):
    r = {"u_model": 0.0, "ood": 0.0}
    for a in AGENTS:
        r.update({f"s_{a}": 1.0, f"c_{a}": 1.0, f"crit_{a}": False, f"warn_{a}": False})
    r.update(kw)
    return pd.DataFrame([r])


def run(t, s=None):
    s = s or settings()
    return VerificationEngine(s).score_table(t, s).iloc[0]


def test_fully_consistent_case_is_accepted():
    out = run(row())
    assert out.acs == pytest.approx(1.0)
    assert out.decision == "ACCEPT"


def test_acs_equals_confidence_weighted_score_minus_uncertainty_penalty():
    t = row(s_historical=0.5, c_historical=0.5, s_weather=0.8, u_model=0.2, ood=0.945)
    out = run(t)
    num = 0.35 * 0.5 * 0.5 + 0.25 * 1 * 1 + 0.25 * 1 * 0.8 + 0.15 * 1 * 1
    den = 0.35 * 0.5 + 0.25 + 0.25 + 0.15
    coverage = den / 1.0
    expected = num / den - 0.10 * 0.2 - 0.10 * 0.5 - 0.10 * (1 - coverage)    # ood 0.945 is half-way up the ramp
    assert out.weighted_score == pytest.approx(num / den)
    assert out.coverage == pytest.approx(coverage)
    assert out.acs == pytest.approx(expected)


def test_scaling_all_weights_does_not_change_the_score():
    t = row(s_historical=0.4, s_soil=0.7, c_soil=0.5)
    a = run(t).acs
    b = run(t, settings(weights={k: 3 * v for k, v in W.items()})).acs
    assert a == pytest.approx(b)


def test_a_critical_finding_vetoes_even_a_perfect_score():
    t = row(crit_soil=True)
    assert run(t).acs == pytest.approx(1.0)
    assert run(t).decision == "FLAG"
    assert run(t, settings(critical_veto=False)).decision == "ACCEPT"


def test_warnings_from_two_agents_block_acceptance():
    assert run(row(warn_weather=True)).decision == "ACCEPT"
    assert run(row(warn_weather=True, warn_soil=True)).decision == "REVIEW"
    assert run(row(warn_weather=True, warn_soil=True), settings(corroboration_rule=False)).decision == "ACCEPT"


def test_thresholds_split_accept_review_flag():
    assert run(row(s_historical=0.0, c_historical=0.0)).decision == "ACCEPT"     # abstention is not evidence against
    mid = row(**{f"s_{a}": 0.7 for a in AGENTS})
    low = row(**{f"s_{a}": 0.3 for a in AGENTS})
    assert run(mid).decision == "REVIEW"
    assert run(low).decision == "FLAG"


def test_abstaining_agent_lowers_coverage_not_the_score():
    out = run(row(s_soil=np.nan))
    assert out.weighted_score == pytest.approx(1.0)
    assert out.coverage == pytest.approx(0.85)
    assert out.pen_coverage == pytest.approx(0.10 * 0.15)


def test_inactive_agent_is_ignored_in_ablation():
    t = row(crit_soil=True, s_soil=0.0)
    s = settings(active_agents=["historical", "crop_requirement", "weather"])
    out = run(t, s)
    assert out.decision == "ACCEPT"
    assert out.acs == pytest.approx(1.0)


def test_vectorised_table_matches_row_by_row():
    rng = np.random.default_rng(0)
    rows = []
    for _ in range(50):
        r = row(**{f"s_{a}": rng.uniform() for a in AGENTS}, **{f"c_{a}": rng.uniform(0.2, 1) for a in AGENTS},
                u_model=rng.uniform(), ood=rng.uniform(0.8, 1.0), warn_weather=bool(rng.integers(2)),
                warn_soil=bool(rng.integers(2)), crit_historical=bool(rng.uniform() < 0.1))
        rows.append(r)
    t = pd.concat(rows, ignore_index=True)
    eng = VerificationEngine(settings())
    whole = eng.score_table(t)
    for i in range(len(t)):
        one = eng.score_table(t.iloc[[i]]).iloc[0]
        assert one.decision == whole.iloc[i].decision
        assert one.acs == pytest.approx(whole.iloc[i].acs)

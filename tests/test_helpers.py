"""The small membership and aggregation functions every agent relies on."""
import math

import pytest

from pramana import config as C
from pramana.agents.base import (INFO, OK, WARNING, rainfed_dependency, ramp_down, ramp_up, severity_from_score,
                                 trapezoid, weighted_geomean)


def test_trapezoid_is_one_inside_the_optimum_and_zero_at_the_limits():
    a, b, c, d = 10, 20, 30, 36          # ECOCROP temperature for rice
    assert trapezoid(25, a, b, c, d) == 1.0
    assert trapezoid(b, a, b, c, d) == 1.0 and trapezoid(c, a, b, c, d) == 1.0
    assert trapezoid(15, a, b, c, d) == pytest.approx(0.5)
    assert trapezoid(33, a, b, c, d) == pytest.approx(0.5)
    assert trapezoid(a, a, b, c, d) == 0.0 and trapezoid(40, a, b, c, d) == 0.0


def test_ramps():
    assert ramp_down(1, 2, 7) == 1.0 and ramp_down(7, 2, 7) == 0.0
    assert ramp_down(4.5, 2, 7) == pytest.approx(0.5)
    assert ramp_up(0, 1, 3) == 0.0 and ramp_up(3, 1, 3) == 1.0
    assert ramp_up(2, 1, 3) == pytest.approx(0.5)


def test_weighted_geomean_is_dominated_by_a_failing_check():
    # one failing check pulls the agent score down far more than an arithmetic mean would
    g = weighted_geomean([1.0, 1.0, 0.0], [1, 1, 1])
    assert g == pytest.approx(0.02 ** (1 / 3))
    assert g < 0.3 < (1 + 1 + 0) / 3
    assert weighted_geomean([0.8, 0.8], [1, 3]) == pytest.approx(0.8)
    assert weighted_geomean([], []) == 1.0


def test_severity_bands():
    assert severity_from_score(0.95) == OK
    assert severity_from_score(0.7) == INFO
    assert severity_from_score(0.3) == WARNING


def test_rainfed_dependency_uses_state_override_when_present():
    cfg = C.crop_config()
    national = cfg["crops"]["Rice"]["rainfed_dependency"]
    assert 0 < national < 1
    punjab = rainfed_dependency("Rice", "Punjab", cfg)
    assert punjab < national          # Punjab rice is almost fully irrigated
    assert rainfed_dependency("Rice", "Nowhere", cfg) == national
    assert not math.isnan(punjab)

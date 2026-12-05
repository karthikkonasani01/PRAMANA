"""Work Package A: the optional coverage policy never changes v2.3 by default and only re-chooses ACCEPT."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pramana import config as C
from pramana.engine.coverage_policy import CoverageEngine, CoveragePolicy
from pramana.serialization import load_model

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def setup():
    pr = load_model(C.MODELS_DIR / "pramana_v23.joblib")
    t = pd.read_csv(ROOT / "reports" / "tables" / "v22_final" / "cases_pred.csv.gz", low_memory=False)
    return pr, t


def test_default_mode_is_exactly_v23(setup):
    pr, t = setup
    a = pr.engine_v23.score_table(t)
    b = CoverageEngine(pr.engine_v23).score_table(t)
    pd.testing.assert_frame_equal(a, b)


def test_coverage_mode_changes_only_accept_review(setup):
    pr, t = setup
    a = pr.engine_v23.score_table(t)
    b = CoverageEngine(pr.engine_v23, CoveragePolicy("coverage", 0.6)).score_table(t)
    assert ((a["decision"] == "FLAG") == (b["decision"] == "FLAG")).all()          # FLAG and vetoes unchanged
    assert np.allclose(a["risk"], b["risk"])                                         # risks unchanged
    changed = a["decision"] != b["decision"]
    assert set(a.loc[changed, "decision"]) | set(b.loc[changed, "decision"]) <= {"ACCEPT", "REVIEW"}


def test_accepted_share_per_year_never_exceeds_share(setup):
    pr, t = setup
    b = CoverageEngine(pr.engine_v23, CoveragePolicy("coverage", 0.5)).score_table(t)
    pred = ~b["is_claim"]
    for y, g in b[pred].groupby(t.loc[pred, "year"]):
        assert (g["decision"] == "ACCEPT").sum() <= int(np.floor(0.5 * len(g) + 1e-9))


def test_claims_untouched(setup):
    pr, t = setup
    c = t.copy()
    c["candidate_is_claim"] = True
    a = pr.engine_v23.score_table(c)
    b = CoverageEngine(pr.engine_v23, CoveragePolicy("coverage", 0.3)).score_table(c)
    assert (a["decision"] == b["decision"]).all()


def test_invalid_settings(setup):
    pr, t = setup
    with pytest.raises(ValueError):
        CoverageEngine(pr.engine_v23, CoveragePolicy("coverage", 0.0)).score_table(t.head(5))
    with pytest.raises(ValueError):
        CoverageEngine(pr.engine_v23, CoveragePolicy("other", 0.5)).score_table(t.head(5))

"""Release fixes (v2.3 final research release): claim-risk terminology, submitted value = prediction, pattern labels."""
import numpy as np
import pandas as pd
import pytest

from pramana import config as C

V23 = C.MODELS_DIR / "pramana_v23.joblib"
T = C.REPORTS / "tables"


@pytest.fixture(scope="module")
def pr23():
    if not V23.exists():
        pytest.skip("run scripts/34_v23_freeze.py first")
    from pramana.serialization import load_model
    return load_model(V23)


@pytest.fixture(scope="module")
def final():
    return {k: pd.read_csv(T / "v22_final" / f"cases_{k}.csv.gz", low_memory=False) for k in ("pred", "claims", "errors")}


def test_claim_risk_is_never_labelled_a_calibrated_probability(pr23, final):
    for k in ("claims", "errors"):
        out = pr23.engine_v23.score_table(final[k])
        assert out["is_claim"].all()
        assert not out["risk_is_calibrated_probability"].any()
        assert (out["risk_type"] == "claim plausibility score (not a calibrated probability)").all()
        assert (out["decision"].to_numpy() == final[k]["v22_decision"].to_numpy()).all()     # decisions unchanged


def test_prediction_risk_labels(pr23, final):
    out = pr23.engine_v23.score_table(final["pred"])
    sup = out["risk_is_calibrated_probability"]
    assert sup.sum() == 917 and (~sup).sum() == 103
    assert (out.loc[~sup, "risk_type"] == "risk score (evidence pattern without calibration data)").all()
    assert ((out["decision"] == "ACCEPT") & ~sup).sum() == 23          # documented: not gated (V6 not selected)


def test_prediction_decisions_unchanged_by_release_fix(pr23):
    R = pd.read_csv(T / "v23_regression" / "cases_model_predictions.csv.gz")
    frozen = R[R.candidate == "v2.3 (frozen engine)"]["decision"].to_numpy()
    P = pd.read_csv(T / "v22_final" / "cases_pred.csv.gz", low_memory=False)
    assert (pr23.engine_v23.score_table(P)["decision"].to_numpy() == frozen).all()


def test_submitted_value_equal_to_prediction_is_a_claim(pr23):
    base = {"crop": "Rice", "state": "Punjab", "season": "Kharif", "year": 2014}
    y = pr23.verify_case(base)["case"]["y_pred"]
    eq = pr23.verify_case({**base, "candidate_yield": y})
    near = pr23.verify_case({**base, "candidate_yield": y * (1 + 1e-6)})
    assert eq["v2"]["is_claim"] and eq["candidate_source"] == "user supplied"
    assert eq["decision"] == near["decision"] and eq["v2"]["decision_reason"] == near["v2"]["decision_reason"]
    assert eq["v2"]["risk_is_calibrated_probability"] is False


def test_explicit_claim_flag_in_batch_tables(pr23, final):
    P = final["pred"].head(50).copy()
    a = pr23.engine_v23.score_table(P)
    P["candidate_is_claim"] = True
    b = pr23.engine_v23.score_table(P)
    assert not a["is_claim"].any() and b["is_claim"].all()
    assert set(b["decision"]) <= {"ACCEPT", "REVIEW", "FLAG"} and not (b["decision"][~b["veto"]] == "FLAG").any()

"""Threshold calibration rules: at most 5% of reliable predictions flagged, at most 10% unreliable among accepted."""
import numpy as np
import pytest

from pramana.evaluation.metrics import calibrate_thresholds, decide_by_threshold, decision_metrics


def synthetic(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    label = rng.choice(np.array(["reliable", "borderline", "unreliable"]), n, p=[0.6, 0.2, 0.2])
    score = np.select([label == "reliable", label == "borderline"],
                      [rng.beta(9, 2, n), rng.beta(5, 3, n)], rng.beta(2, 4, n))
    return score, label


def test_calibrated_thresholds_meet_both_rules_on_the_calibration_set():
    score, label = synthetic()
    t_accept, t_flag = calibrate_thresholds(score, label)
    assert t_accept >= t_flag
    d = decide_by_threshold(score, None, np.zeros(len(score)), t_accept, t_flag)
    assert np.mean(d[label == "reliable"] == "FLAG") <= 0.05
    accepted = d == "ACCEPT"
    assert accepted.sum() >= 10
    assert np.mean(label[accepted] == "unreliable") <= 0.10


def test_flag_threshold_is_the_largest_allowed():
    score, label = synthetic(seed=1)
    _, t_flag = calibrate_thresholds(score, label)
    rel = np.sort(score[label == "reliable"])
    # moving the FLAG threshold noticeably higher would flag more than 5% of reliable predictions
    assert np.mean(rel < t_flag + 0.05) > 0.05


def test_veto_is_applied_after_thresholds():
    score = np.array([0.99, 0.99, 0.2])
    d = decide_by_threshold(score, [False, True, False], [0, 0, 0], 0.9, 0.5)
    assert list(d) == ["ACCEPT", "FLAG", "FLAG"]


def test_decision_metrics_on_a_hand_checked_example():
    dec = np.array(["ACCEPT", "FLAG", "REVIEW", "FLAG", "ACCEPT"])
    lab = np.array(["reliable", "reliable", "unreliable", "unreliable", "unreliable"])
    m = decision_metrics(dec, lab, score=[0.9, 0.5, 0.6, 0.2, 0.95])
    assert m["n"] == 5
    assert m["false_rejection_pct"] == pytest.approx(50.0)           # 1 of 2 reliable flagged
    assert m["false_acceptance_pct"] == pytest.approx(100 / 3)       # 1 of 3 unreliable accepted
    assert m["detected_pct"] == pytest.approx(200 / 3)               # 2 of 3 unreliable not accepted
    assert m["flag_precision_pct"] == pytest.approx(50.0)            # 1 of 2 flags is unreliable
    assert m["flag_recall_pct"] == pytest.approx(100 / 3)
    assert m["unreliable_in_accepted_pct"] == pytest.approx(50.0)
    assert 0 <= m["auroc_pct"] <= 100


def test_conformal_baseline_scores_outside_candidates_lowest():
    import pandas as pd
    from pramana.evaluation.experiments import conformal_score
    t = pd.DataFrame({"y_lo": [1.0, 1.0, 1.0], "y_hi": [2.0, 2.0, 2.0], "y_pred": [1.5, 4.0, 0.2], "u_model": [0.3, 0.3, 0.3]})
    s = conformal_score(t)
    assert s[0] == pytest.approx(0.7)              # inside: 1 - interval uncertainty
    assert s[1] < 0 and s[2] < 0                    # outside: below every inside candidate
    assert s[2] < s[1]                              # 0.2 is further outside (in log widths) than 4.0

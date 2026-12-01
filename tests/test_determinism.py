"""Same inputs must give the same outputs.

Re-training from the data reproduces the saved models. Across operating systems (the saved v1 model was
trained on Windows 11, the CI runs on Linux) floating-point results of log/exp and of the threshold search
differ in the last bits (measured: <= 3e-14 in the dataset, <= 1.4e-15 relative in interval bounds), so
the comparison uses a relative tolerance of 1e-9 - eight orders of magnitude above that noise and far
below anything that could change a decision. On a single machine the results are bit-identical
(test_agent_table_is_deterministic, test_v2_pipeline_is_bit_identical_on_one_machine).
"""
import numpy as np
import pandas as pd

from pramana.models.yield_model import YieldModel, make_yield_model

RTOL = 1e-9


def test_retrained_yield_model_reproduces_the_saved_one(pr, data):
    train, test = data[data.split == "train"], data[data.split == "test"]
    fresh = YieldModel("enhanced").fit(train)
    assert np.allclose(fresh.predict(test), pr.model.predict(test), rtol=RTOL, atol=0)
    lo_a, hi_a = fresh.predict_interval(test)
    lo_b, hi_b = pr.model.predict_interval(test)
    assert np.allclose(lo_a, lo_b, rtol=RTOL, atol=0) and np.allclose(hi_a, hi_b, rtol=RTOL, atol=0)
    assert np.allclose(fresh.ood_score(test), pr.model.ood_score(test), rtol=RTOL, atol=1e-12)


def test_retrained_v2_model_reproduces_the_saved_one(pr2, data):
    train, test = data[data.split == "train"], data[data.split == "test"]
    fresh = make_yield_model("residual").fit(train)
    assert np.allclose(fresh.predict(test), pr2.model.predict(test), rtol=RTOL, atol=0)
    lo_a, hi_a = fresh.predict_interval(test)
    lo_b, hi_b = pr2.model.predict_interval(test)
    assert np.allclose(lo_a, lo_b, rtol=RTOL, atol=0) and np.allclose(hi_a, hi_b, rtol=RTOL, atol=0)


def test_agent_table_is_deterministic(pr, data):
    part = data[data.split == "test"].head(40)
    a, b = pr.agent_table(part), pr.agent_table(part)
    assert a.equals(b)
    assert pr.engine.score_table(a).equals(pr.engine.score_table(b))


def test_v2_pipeline_is_bit_identical_on_one_machine(pr2, data):
    part = data[data.split == "test"].head(40)
    a, b = pr2.agent_table(part), pr2.agent_table(part)
    pd.testing.assert_frame_equal(a, b)
    assert pr2.engine_v2.score_table(a).equals(pr2.engine_v2.score_table(b))

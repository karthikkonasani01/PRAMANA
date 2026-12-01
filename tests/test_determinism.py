"""Same inputs must always give the same outputs: re-training from the data reproduces the saved model exactly."""
import numpy as np

from pramana.models.yield_model import YieldModel


def test_retrained_yield_model_reproduces_the_saved_one(pr, data):
    train, test = data[data.split == "train"], data[data.split == "test"]
    fresh = YieldModel("enhanced").fit(train)
    assert np.array_equal(fresh.predict(test), pr.model.predict(test))
    lo_a, hi_a = fresh.predict_interval(test)
    lo_b, hi_b = pr.model.predict_interval(test)
    assert np.array_equal(lo_a, lo_b) and np.array_equal(hi_a, hi_b)
    assert np.array_equal(fresh.ood_score(test), pr.model.ood_score(test))


def test_agent_table_is_deterministic(pr, data):
    part = data[data.split == "test"].head(40)
    a, b = pr.agent_table(part), pr.agent_table(part)
    assert a.equals(b)
    assert pr.engine.score_table(a).equals(pr.engine.score_table(b))

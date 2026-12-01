"""Geographic and missing-data behaviour (Phase 7)."""
import numpy as np
import pandas as pd

from pramana.agents import HistoricalEvidenceAgent
from pramana.models.forecasters import refill_history
from pramana.models.yield_model import make_yield_model


def loso_split(data: pd.DataFrame, state: str) -> pd.DataFrame:
    """Same rule as scripts/08_build_benchmark.py (category G)."""
    held = data["state"] == state
    d = data.copy()
    d.loc[held & d.split.isin(["train", "validation"]), "split"] = "unused"
    d.loc[~held & (d.split == "test"), "split"] = "unused"
    return refill_history(d, d.split == "train")


def test_leave_one_state_out_never_trains_or_calibrates_on_the_held_out_state(data):
    d = loso_split(data, "Punjab")
    assert not (d[d.split.isin(["train", "validation"])]["state"] == "Punjab").any()
    assert set(d[d.split == "test"]["state"]) == {"Punjab"}
    m = make_yield_model("residual").fit(d[d.split == "train"])
    assert "Punjab" not in {s for s, _ in m.climatology_.index}


def test_historical_agent_without_local_history_abstains_for_that_state(data):
    hist = data[data.split.isin(["train", "validation"]) & (data.state != "Punjab")]
    ag = HistoricalEvidenceAgent().fit(hist, district=None)
    rep = ag.check(dict(crop="Wheat", state="Punjab", season="Rabi", year=2013, y_pred=4.5))
    full = HistoricalEvidenceAgent().fit(data[data.split.isin(["train", "validation"])], district=None)
    rep_full = full.check(dict(crop="Wheat", state="Punjab", season="Rabi", year=2013, y_pred=4.5))
    assert rep.confidence < rep_full.confidence


def test_ood_score_tolerates_missing_weather(pr2, data):
    row = data[data.split == "test"].head(3).copy()
    row[["t2m", "tmax", "rh", "srad", "gwr", "tmin_winter"]] = np.nan
    assert np.isfinite(pr2.model.ood_score(row)).all()


def test_withdrawn_history_is_never_accepted(pr2, data):
    from pramana.evaluation.benchmark_eval import empty_hist, table_for
    rows = data[data.split == "test"].head(25)
    cand = pr2.candidates(rows)
    t, _ = table_for(pr2, rows, cand, hist_agent=empty_hist(pr2))
    assert (pr2.engine_v2.score_table(t)["decision"] != "ACCEPT").all()


def test_partial_imd_annual_does_not_trigger_an_impossible_weather_veto(pr2, data):
    r = data[(data.state == "Karnataka") & (data.year == 2012) & (data.window == "KH")].head(1)
    assert r["rain_annual_partial"].iloc[0] == 1
    rep = pr2.agents["weather"].check(pr2._case(r.iloc[0], pr2.candidates(r).iloc[0]))
    assert "IMPOSSIBLE_WEATHER_INPUT" not in rep.flags

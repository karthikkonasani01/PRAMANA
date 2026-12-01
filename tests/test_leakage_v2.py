"""Phase 2 leakage tests: temporal folds, target leakage, preprocessing, calibration, season alignment."""
import math

import numpy as np
import pandas as pd
import pytest

from pramana import config as C
from pramana.data.integrate import add_history_features, load_imd_state
from pramana.evaluation.temporal import TUNING_YEARS, BENCHMARK_YEARS, check_fold, expanding_fold, relabel, three_way_fold
from pramana.models.yield_model import FEATURE_SETS, YieldModel

OUTCOME_COLUMNS = {"yield_t_ha", "production_t", "area_ha", "n_districts", "record_issue", "record_category", "record_trusted"}


# ---------------------------------------------------------------- temporal
@pytest.mark.parametrize("year", list(TUNING_YEARS) + list(BENCHMARK_YEARS))
def test_three_way_folds_respect_time(data, year):
    fold = three_way_fold(year)
    d = relabel(data, fold)
    check_fold(d, fold)
    assert d["year"].max() == year                                  # nothing after the target year is visible
    assert set(d.loc[d.split == "validation", "year"]) <= {year - 2, year - 1}


def test_fixed_benchmark_is_the_2012_three_way_fold(data):
    d = relabel(data, three_way_fold(2012))
    for s in ("train", "validation"):
        assert set(d.loc[d.split == s, "year"]) == set(data.loc[data.split == s, "year"])


def test_tuning_years_never_include_benchmark_years():
    assert not set(TUNING_YEARS) & set(BENCHMARK_YEARS)
    assert expanding_fold(2011).train_end == 2010


# ---------------------------------------------------------------- target leakage
def test_no_model_uses_an_outcome_column():
    for name, fs in FEATURE_SETS.items():
        assert not (set(fs["num"]) | set(fs["cat"])) & OUTCOME_COLUMNS, name


def test_a_records_own_yield_never_enters_its_own_features(data):
    """Change one record's yield: its own history features must not move; only later years may."""
    base = data[["state", "crop", "season", "year", "split", "yield_t_ha"]].copy()
    g = base[(base.crop == "Wheat") & (base.state == "Punjab") & (base.season == "Rabi")].sort_values("year")
    target = g.index[len(g) // 2]
    district = pd.DataFrame(columns=["state", "crop", "season", "year", "district", "area_ha", "yield_t_ha",
                                     "plausible_min", "ceiling"])
    a = add_history_features(base, district=district)
    changed = base.copy()
    changed.loc[target, "yield_t_ha"] *= 3.0
    b = add_history_features(changed, district=district)
    cols = ["lag1_log", "mean3_log", "n_prev"]
    assert np.allclose(a.loc[target, cols].astype(float), b.loc[target, cols].astype(float))
    later = g.index[g.year > base.loc[target, "year"]][:1]
    assert not np.allclose(a.loc[later, "lag1_log"], b.loc[later, "lag1_log"])   # the change is visible next year


# ---------------------------------------------------------------- preprocessing
def test_scalers_are_fitted_on_training_rows_only(data):
    train = data[data.split == "train"]
    m = YieldModel("baseline").fit(train)
    sc = m.point_.named_steps["prep"].named_transformers_["num"]
    assert np.allclose(sc.mean_, train[FEATURE_SETS["baseline"]["num"]].mean().to_numpy())


def test_weather_climatology_comes_from_training_years(pr):
    assert pr.model.train_years_[1] <= C.states_config()["split"]["train"][1]


# ---------------------------------------------------------------- calibration
def test_conformal_offset_uses_only_the_calibration_years(pr, data):
    val = data[data.split == "validation"]
    lo, hi = pr.model.predict_interval(val)
    y = val["yield_t_ha"].to_numpy()
    s = np.maximum(np.log(lo) - np.log(y), np.log(y) - np.log(hi))
    n = len(s)
    q = float(np.quantile(s, min(1.0, math.ceil((n + 1) * 0.8) / n)))
    assert q == pytest.approx(pr.yield_agent.q_, rel=1e-9, abs=1e-12)


# ---------------------------------------------------------------- season alignment
def test_rabi_rainfall_is_october_of_the_crop_year_to_march_of_the_next(data):
    raw = pd.read_csv(C.IMD_SUBDIV).set_index(["SUBDIVISION", "YEAR"])
    imd, _ = load_imd_state()
    sub = C.states_config()["imd_subdivisions"]["Punjab"]
    assert len(sub) == 1
    y = 2005
    expected = raw.loc[(sub[0], y), ["OCT", "NOV", "DEC"]].sum() + raw.loc[(sub[0], y + 1), ["JAN", "FEB", "MAR"]].sum()
    got = imd[(imd.state == "Punjab") & (imd.year == y)]["RB"].iloc[0]
    assert got == pytest.approx(expected)

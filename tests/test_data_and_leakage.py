"""Integrity of the integrated dataset, the base-paper leakage finding, and no peeking at the test years."""
import numpy as np
import pytest

from pramana import config as C
from pramana.data.integrate import season_window

SPLIT = C.states_config()["split"]


def test_one_row_per_state_crop_season_year(data):
    assert not data.duplicated(["state", "crop", "season", "year"]).any()


def test_years_and_splits(data):
    assert data.year.min() >= 1997 and data.year.max() <= 2014
    for name, (y0, y1) in SPLIT.items():
        part = data[data.split == name]
        assert len(part) > 0
        assert part.year.between(y0, y1).all(), name


def test_yields_within_plausible_limits_and_minimum_area(data):
    crops = C.crop_config()["crops"]
    assert set(data.crop) <= set(crops)
    for crop, g in data.groupby("crop"):
        assert (g.yield_t_ha <= crops[crop]["yield_ceiling_t_ha"]).all(), crop
        assert (g.yield_t_ha >= crops[crop]["plausible_min_t_ha"]).all(), crop
    assert (data.area_ha >= C.states_config()["min_area_ha"]).all()


def test_rainfall_departure_is_consistent(data):
    d = data.dropna(subset=["rain_season_mm", "rain_normal_mm", "rain_dep_pct"])
    calc = 100 * (d.rain_season_mm / d.rain_normal_mm - 1)
    assert np.allclose(calc, d.rain_dep_pct, atol=1e-6)


def test_season_windows():
    assert season_window("Wheat", "Rabi") == "RB"
    assert season_window("Rice", "Kharif") == "KH"
    assert season_window("Rice", "Winter") == "KH"       # winter (aman) rice grows through the monsoon
    assert season_window("Potato", "Winter") == "RB"
    assert season_window("Rice", "Summer") == "SM"
    assert season_window("Maize", "Whole Year") == "AN"


def _history_case(scale_from_year=None):
    import pandas as pd
    from pramana.data.integrate import add_history_features
    years = list(range(2000, 2012))
    ys = [2.0 + 0.05 * i for i in range(len(years))]
    df = pd.DataFrame({"state": "S", "crop": "Maize", "season": "Kharif", "year": years, "yield_t_ha": ys,
                       "split": ["train" if y <= 2009 else "validation" for y in years]})
    dist = pd.DataFrame([{"state": "S", "crop": "Maize", "season": "Kharif", "district": d, "year": y,
                          "area_ha": 1000.0, "production_t": 1000.0 * v, "yield_t_ha": v, "ceiling": 10.0,
                          "plausible_min": 0.2} for d in "AB" for y, v in zip(years, ys)])
    if scale_from_year is not None:
        df.loc[df.year >= scale_from_year, "yield_t_ha"] *= 5
        dist.loc[dist.year >= scale_from_year, "yield_t_ha"] *= 5
    return add_history_features(df, district=dist).set_index("year")


def test_history_features_use_only_earlier_years():
    """Changing the yields of year Y and later must not change any history feature of year Y.

    Only exception (by design): a record with no earlier record at all is filled with the crop's mean over the
    training years (1997-2009), a constant that never contains validation or test yields."""
    from pramana.data.integrate import HISTORY_COLS
    a, b = _history_case(), _history_case(scale_from_year=2008)
    with_past = a.index[(a.n_prev > 0) & (a.index <= 2008)]
    assert len(with_past) == 8
    assert np.allclose(a.loc[with_past, HISTORY_COLS].to_numpy(float), b.loc[with_past, HISTORY_COLS].to_numpy(float))
    assert a.loc[2008, "lag1_log"] == pytest.approx(np.log(2.0 + 0.05 * 7))      # the 2007 yield
    assert a.loc[2000, "lag1_log_missing"] == 1.0 and a.loc[2000, "n_prev"] == 0
    train_mean = np.log(a.loc[a.split == "train", "yield_t_ha"]).mean()
    assert a.loc[2000, "lag1_log"] == pytest.approx(train_mean)                 # fallback = training-years mean


def test_history_features_in_the_dataset_come_from_earlier_records(data):
    """Every non-missing lag1_log equals the log yield of a strictly earlier year of the same crop-state-season."""
    d = data.sort_values(["crop", "state", "season", "year"])
    for _, g in d.groupby(["crop", "state", "season"]):
        ly = dict(zip(g.year, np.log(g.yield_t_ha)))
        for r in g[g.lag1_log_missing == 0].itertuples():
            earlier = [ly[y] for y in ly if r.year - 3 <= y < r.year]
            assert any(np.isclose(r.lag1_log, v) for v in earlier)


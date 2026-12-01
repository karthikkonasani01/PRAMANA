"""Temporal evaluation designs used in PRAMANA v2.

Fixed benchmark (kept from v1 for comparability)
    train 1997-2009 | calibration ("validation") 2010-2011 | test 2012-2014
    The test years were used in v1 and influenced v1 design decisions, so in v2 they are a
    *previously-seen benchmark*: no v2 choice is tuned on them.

Rolling origin with the same three-way structure (v2)
    for a target year Y:  train <= Y-3  |  calibration Y-2..Y-1  |  predict Y
    For Y = 2012 this is exactly the fixed benchmark. Years Y <= 2011 give out-of-fold (OOF)
    predictions for tuning models, verifier fusion weights and decision thresholds.

Expanding window for point forecasts (v2 model selection)
    for a target year Y:  train <= Y-1  |  predict Y
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

FIRST_YEAR = 1997
TUNING_YEARS = tuple(range(2004, 2012))      # OOF years used for every v2 tuning decision
BENCHMARK_YEARS = (2012, 2013, 2014)         # previously-seen v1 test years


@dataclass(frozen=True)
class Fold:
    test_year: int
    train_end: int            # last training year (inclusive)
    cal_years: tuple          # calibration years (may be empty)

    @property
    def name(self) -> str:
        return f"Y{self.test_year}"


def three_way_fold(test_year: int, cal_len: int = 2) -> Fold:
    return Fold(test_year, test_year - cal_len - 1, tuple(range(test_year - cal_len, test_year)))


def expanding_fold(test_year: int) -> Fold:
    return Fold(test_year, test_year - 1, ())


def relabel(data: pd.DataFrame, fold: Fold) -> pd.DataFrame:
    """Copy of `data` restricted to years <= test_year, with `split` set to train / validation / test
    for the fold (so that Pramana.fit and YieldModel see only the right years)."""
    d = data[data["year"] <= fold.test_year].copy()
    d["split"] = "unused"
    d.loc[d["year"] <= fold.train_end, "split"] = "train"
    if fold.cal_years:
        d.loc[d["year"].isin(fold.cal_years), "split"] = "validation"
    d.loc[d["year"] == fold.test_year, "split"] = "test"
    return d


def check_fold(d: pd.DataFrame, fold: Fold) -> None:
    """Raise if a fold would leak: training must end before calibration, calibration before the test year."""
    tr, va, te = (d[d["split"] == s]["year"] for s in ("train", "validation", "test"))
    assert te.nunique() <= 1 and (te.empty or te.iloc[0] == fold.test_year)
    assert tr.empty or tr.max() < fold.test_year
    if not va.empty:
        assert tr.max() < va.min() and va.max() < fold.test_year

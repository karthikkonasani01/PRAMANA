"""The base paper's dataset, prepared exactly as described in Section III-E.

Source file: Kaggle "Crop Yield Prediction Dataset" (patelris) -> yield_df.csv,
which is reference [50] of the base paper.

Steps (paper, Section III-E):
  1. drop 'Unnamed: 0'
  2. keep India rows only (4,048) -> drop 'Area'
  3. remove exact duplicates (664) -> 3,384 rows
  4. remove outliers with the IQR rule on yield and pesticides (242) -> 3,142 rows
  5. drop 'Year' from the model inputs
  6. StandardScaler on numeric features, one-hot on 'Item'

Running these steps on the public file reproduces the paper's Table 1 statistics
(temperature, pesticide and yield columns) to two decimals. Two differences are
reported by `describe_differences()`:
  * the file contains 8 crops for India (incl. Maize and Cassava), not 6;
  * India's rainfall in the file is a constant 1083 mm/yr (World Bank long-term
    average), while the paper's Table 1 shows a year-varying rainfall series.
"""
from __future__ import annotations

import pandas as pd

from pramana.config import BASE_YIELD_DF

TARGET = "hg/ha_yield"
NUMERIC = ["average_rain_fall_mm_per_year", "pesticides_tonnes", "avg_temp"]
CATEGORICAL = ["Item"]
HG_PER_HA_TO_T_PER_HA = 1.0 / 10_000.0  # 1 t/ha = 10,000 hg/ha


def iqr_mask(s: pd.Series, k: float = 1.5) -> pd.Series:
    """Boolean mask of values inside [Q1 - k*IQR, Q3 + k*IQR] (paper eq. 2)."""
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    return (s >= q1 - k * iqr) & (s <= q3 + k * iqr)


def load_base_india(path=BASE_YIELD_DF, keep_year: bool = True) -> tuple[pd.DataFrame, dict]:
    """Return the cleaned India dataset and a dict with the row counts per step.

    `keep_year=True` keeps the Year column so that leakage-aware splits can use it;
    it is never used as a model input in the paper protocol.
    """
    log: dict[str, int] = {}
    df = pd.read_csv(path)
    log["raw_rows_all_countries"] = len(df)
    df = df.drop(columns=["Unnamed: 0"])
    df = df[df["Area"] == "India"].drop(columns=["Area"])
    log["india_rows"] = len(df)

    n_before = len(df)
    df = df.drop_duplicates()
    log["duplicates_removed"] = n_before - len(df)
    log["after_dedup"] = len(df)

    mask = iqr_mask(df[TARGET]) & iqr_mask(df["pesticides_tonnes"])
    log["outliers_removed"] = int((~mask).sum())
    df = df[mask].reset_index(drop=True)
    log["after_outliers"] = len(df)
    log["n_crops"] = df["Item"].nunique()

    if not keep_year:
        df = df.drop(columns=["Year"])
    return df, log


def describe_differences(df: pd.DataFrame) -> dict:
    """Facts about the public file that differ from what the paper states."""
    return {
        "crops_in_file": sorted(df["Item"].unique().tolist()),
        "n_crops_in_file": int(df["Item"].nunique()),
        "n_crops_stated_in_paper": 6,
        "rainfall_unique_values": sorted(df["average_rain_fall_mm_per_year"].unique().tolist()),
        "paper_table1_rainfall": {"mean": 1149.49, "std": 100.19, "min": 935.9, "max": 1401.4},
        "rows_per_crop_year_median": float(df.groupby(["Item", "Year"]).size().median()),
    }

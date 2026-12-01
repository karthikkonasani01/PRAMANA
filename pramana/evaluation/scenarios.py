"""Stage 6 - test scenarios: normal, noisy and contradictory cases (slide 11).

normal         real held-out records, unchanged
noisy          the same records with realistic measurement / entry noise on the inputs
               (gauge rainfall x lognormal(0, 10%) shared by season and annual totals,
               temperatures +-0.5 C, humidity +-3 pts, soil wetness +-0.03, soil pH +-0.2);
               `level` scales all of them for the robustness curve
contradictory  the same records with ONE injected contradiction. These cases must not be
               trusted, whatever number the model produces:
    unit_error_x10      candidate multiplied by 10 (t/ha vs. quintal/ha confusion)
    unit_error_div10    candidate divided by 10
    above_ceiling       candidate above the crop's maximum plausible state-average yield
    season_mismatch     crop declared in a season it is not grown in (wheat in Kharif,
                        soybean in Summer, ...), with that season's weather
    crop_climate        season temperature far outside what the crop tolerates
    impossible_weather  physically impossible weather (negative rain, RH > 100%, ...)
    impossible_soil     soil pH far outside the crop's limits, negative organic carbon, ...
    drought_bumper      severe drought inputs but a candidate claiming a bumper harvest

Ground truth
    normal / noisy:  reliable if |error| <= 15%, unreliable if > 30%, borderline otherwise
    contradictory:   unreliable
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from pramana import config as C
from pramana.agents.base import rainfed_dependency
from pramana.data.integrate import season_window

CONTRADICTIONS = ["unit_error_x10", "unit_error_div10", "above_ceiling", "season_mismatch",
                  "crop_climate", "impossible_weather", "impossible_soil", "drought_bumper"]
WEATHER_FIELDS = ["rain_season_mm", "rain_normal_mm", "rain_normal_sd", "rain_dep_pct", "t2m", "tmax", "rh", "srad",
                  "gwr", "nasa_prec_season"]
INVALID_SEASONS = {"Wheat": ["Kharif", "Autumn"], "Soybean": ["Summer", "Winter", "Autumn"], "Sorghum": ["Winter"]}


def label_from_ape(ape: np.ndarray, reliable: float = 0.15, unreliable: float = 0.30) -> np.ndarray:
    return np.where(ape <= reliable, "reliable", np.where(ape <= unreliable, "borderline", "unreliable"))


def _recompute_dep(x: pd.DataFrame) -> pd.DataFrame:
    x["rain_dep_pct"] = 100.0 * (x["rain_season_mm"] / x["rain_normal_mm"] - 1.0)
    return x


def make_noisy(df: pd.DataFrame, rng: np.random.Generator, level: float = 1.0) -> pd.DataFrame:
    """Measurement / entry noise. Season and annual rainfall come from the same gauges, so
    they share one error factor (for Whole-Year crops they are the same number); NASA
    rainfall is an independent source and gets its own error. Level 1 = typical noise."""
    x = df.copy()
    n = len(x)
    gauge = np.exp(rng.normal(0, 0.10 * level, n))
    x["rain_season_mm"] = x["rain_season_mm"] * gauge
    x["rain_annual_mm"] = x["rain_annual_mm"] * gauge
    x.loc[x["window"] == "AN", "rain_annual_mm"] = x.loc[x["window"] == "AN", "rain_season_mm"]
    x["nasa_prec_season"] = x["nasa_prec_season"] * np.exp(rng.normal(0, 0.10 * level, n))
    for col in ["t2m", "tmax", "tmin_winter", "t2m_annual"]:
        x[col] = x[col] + rng.normal(0, 0.5 * level, n)
    x["rh"] = np.clip(x["rh"] + rng.normal(0, 3 * level, n), 1, 100)
    x["gwr"] = np.clip(x["gwr"] + rng.normal(0, 0.03 * level, n), 0.01, 1)
    x["soil_ph"] = x["soil_ph"] + rng.normal(0, 0.2 * level, n)
    return _recompute_dep(x)


class ContradictionFactory:
    """Builds contradictory variants of real records. Needs the full integrated dataset to
    borrow the weather of another season (season_mismatch) and the fitted model to
    produce the candidate."""

    def __init__(self, full_data: pd.DataFrame, pramana, rng: np.random.Generator):
        self.full = full_data
        self.pr = pramana
        self.rng = rng
        self.cfg = C.crop_config()
        # one weather vector per (state, year, window) borrowed from any crop
        self.weather_ = full_data.groupby(["state", "year", "window"])[WEATHER_FIELDS].first()

    def build(self, base: pd.DataFrame, kind: str, n: int) -> tuple[pd.DataFrame, pd.DataFrame]:
        rng = self.rng
        pool = base
        if kind == "season_mismatch":
            pool = base[base["crop"].isin(INVALID_SEASONS)]
        elif kind == "drought_bumper":
            d = np.array([rainfed_dependency(c, s, self.cfg) for c, s in zip(base["crop"], base["state"])])
            pool = base[(d >= 0.4) & base["window"].isin(["KH", "AN"]) & (base["rain_normal_mm"] >= 200)]
        if len(pool) == 0:
            return pool.iloc[0:0], pd.DataFrame()
        idx = rng.choice(pool.index.to_numpy(), size=n, replace=len(pool) < n)
        x = pool.loc[idx].copy().reset_index(drop=True)
        original = x.copy()                  # unmodified records (for the drought_bumper candidate)

        if kind == "season_mismatch":
            keep = []
            for i, r in x.iterrows():
                new_season = rng.choice(INVALID_SEASONS[r["crop"]])
                w = season_window(r["crop"], new_season)
                key = (r["state"], r["year"], w)
                if key in self.weather_.index:
                    x.loc[i, "season"] = new_season
                    x.loc[i, "window"] = w
                    for f in WEATHER_FIELDS:
                        x.loc[i, f] = self.weather_.loc[key, f]
                    keep.append(i)
            x = x.loc[keep].reset_index(drop=True)
            original = original.loc[keep].reset_index(drop=True)
        elif kind == "crop_climate":
            tmax_crop = x["crop"].map(lambda c: self.cfg["crops"][c]["ecocrop"]["TMAX"])
            shift = tmax_crop + rng.uniform(4, 9, len(x)) - x["t2m"]
            x["t2m"] = x["t2m"] + shift
            x["tmax"] = x["tmax"] + shift
        elif kind == "impossible_weather":
            choice = rng.integers(0, 4, len(x))
            for i, c in enumerate(choice):
                if c == 0:
                    x.loc[i, "rain_season_mm"] = -rng.uniform(10, 200)
                elif c == 1:
                    x.loc[i, "rain_annual_mm"] = rng.uniform(13000, 20000)
                elif c == 2:
                    x.loc[i, "rh"] = rng.uniform(105, 140)
                else:
                    x.loc[i, "t2m"] = rng.uniform(48, 60)
            x = _recompute_dep(x)
        elif kind == "impossible_soil":
            choice = rng.integers(0, 3, len(x))
            for i, c in enumerate(choice):
                eco = self.cfg["crops"][x.loc[i, "crop"]]["ecocrop"]
                if c == 0:
                    x.loc[i, "soil_ph"] = eco["PHMIN"] - rng.uniform(1.3, 2.0)
                elif c == 1:
                    x.loc[i, "soil_ph"] = eco["PHMAX"] + rng.uniform(1.3, 2.0)
                else:
                    x.loc[i, "soil_oc_pct"] = -rng.uniform(0.1, 1.0)
        elif kind == "drought_bumper":
            x["rain_season_mm"] = x["rain_normal_mm"] * rng.uniform(0.25, 0.45, len(x))
            x["nasa_prec_season"] = x["nasa_prec_season"] * (x["rain_season_mm"] / x["rain_normal_mm"]).clip(upper=1)
            x["gwr"] = (x["gwr"] - 0.15).clip(lower=0.2)
            x["tmax"] = x["tmax"] + 2.5
            x = _recompute_dep(x)

        cand = self.pr.candidates(x)
        if kind == "unit_error_x10":
            cand["y_pred"] = cand["y_pred"] * 10
        elif kind == "unit_error_div10":
            cand["y_pred"] = cand["y_pred"] / 10
        elif kind == "above_ceiling":
            ceil = x["crop"].map(lambda c: self.cfg["crops"][c]["yield_ceiling_t_ha"]).to_numpy()
            cand["y_pred"] = ceil * rng.uniform(1.05, 1.6, len(x))
        elif kind == "drought_bumper":
            normal_pred = self.pr.model.predict(original)
            cand["y_pred"] = normal_pred * rng.uniform(1.35, 1.6, len(x))
        return x, cand


def build_scenarios(split_df: pd.DataFrame, full_data: pd.DataFrame, pramana, seed: int, n_per_type: int) -> dict:
    """Return {scenario: (inputs, candidates, truth, meta)} for one split."""
    rng = np.random.default_rng(seed)
    out = {}
    base = split_df.reset_index(drop=True)
    cand = pramana.candidates(base)
    ape = np.abs(cand["y_pred"].to_numpy() - base["yield_t_ha"].to_numpy()) / base["yield_t_ha"].to_numpy()
    out["normal"] = (base, cand, label_from_ape(ape), pd.Series(["normal"] * len(base)))

    noisy = make_noisy(base, rng)
    cand_n = pramana.candidates(noisy)
    ape_n = np.abs(cand_n["y_pred"].to_numpy() - noisy["yield_t_ha"].to_numpy()) / noisy["yield_t_ha"].to_numpy()
    out["noisy"] = (noisy, cand_n, label_from_ape(ape_n), pd.Series(["noisy"] * len(noisy)))

    fac = ContradictionFactory(full_data, pramana, rng)
    xs, cs, kinds = [], [], []
    for kind in CONTRADICTIONS:
        x, c = fac.build(base, kind, n_per_type)
        if len(x):
            xs.append(x); cs.append(c); kinds += [kind] * len(x)
    X = pd.concat(xs, ignore_index=True)
    Cd = pd.concat(cs, ignore_index=True)
    Cd.index = X.index
    out["contradictory"] = (X, Cd, np.array(["unreliable"] * len(X)), pd.Series(kinds))
    return out

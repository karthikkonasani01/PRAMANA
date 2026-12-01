"""Weather Agent - is the weather plausible, how unusual was it for THIS PLACE and
season, and does the prediction respond to it in the agronomically right direction?

Evidence source: IMD rainfall (state-season totals and 1961-2010 normals) and NASA
POWER weather; local climatology is learned from the training years only.

Checks
  plausibility        physically possible values (critical if not)
  source_agreement    IMD gauge rainfall vs. NASA POWER rainfall for the same window;
                      a large disagreement points to a data problem
  anomaly             z-scores of temperature, heat extreme, humidity and soil wetness
                      against the state-season climatology (critical beyond 6 sigma)
  rainfall_category   IMD categories: large deficient (<= -60%), deficient (-20..-59%),
                      normal, excess (+20..+59%), large excess (>= +60%)
  weather_response    if the season was stressful (drought / heat), the model must not
                      predict MORE than it predicts for the same case under normal weather
                      (counterfactual from the Yield Prediction Agent)
"""
from __future__ import annotations

import math

import pandas as pd

from pramana import config as C
from pramana.agents.base import (CRITICAL, INFO, OK, WARNING, Agent, AgentReport, Evidence, is_missing,
                                 rainfed_dependency, ramp_down, ramp_up)

CLIM_COLS = ["t2m", "tmax", "tmin_winter", "rh", "gwr"]
MONSOON_WINDOWS = {"KH", "AN"}


class WeatherAgent(Agent):
    name = "weather"

    def __init__(self, crop_cfg: dict | None = None, source_ratio_limit: float | None = None):
        self.cfg = crop_cfg or C.crop_config()
        self.plaus = self.cfg["plausibility"]
        self.source_ratio_limit = source_ratio_limit

    def fit(self, history: pd.DataFrame) -> "WeatherAgent":
        """Climatology per (state, window) from the training years."""
        g = history.groupby(["state", "window"])[CLIM_COLS]
        self.mean_ = g.mean()
        self.std_ = g.std().fillna(0)
        # tolerance for IMD-vs-NASA disagreement: 99.5th percentile of the training log-ratio
        if self.source_ratio_limit is None:
            lr = ((history["rain_season_mm"] + 20) / (history["nasa_prec_season"] + 20)).apply(math.log).abs()
            self.source_ratio_limit = float(math.exp(lr.quantile(0.995)))
        return self

    def _z(self, case: dict, col: str):
        key = (case.get("state"), case.get("window"))
        if key not in self.mean_.index or is_missing(case.get(col)):
            return None
        m, s = self.mean_.loc[key, col], self.std_.loc[key, col]
        floor = {"t2m": 0.5, "tmax": 0.8, "tmin_winter": 1.0, "rh": 3.0, "gwr": 0.04}[col]
        return (case[col] - m) / max(s, floor)

    def check(self, case: dict) -> AgentReport:
        items, flags = [], []
        p = self.plaus
        n_present = 0

        # ---------------------------------------------------------------- 1. plausibility
        bounds = {"rain_season_mm": p["rain_season_mm"], "rain_annual_mm": p["rain_annual_mm"], "t2m": p["t2m_c"],
                  "tmax": p["tmax_c"], "tmin_winter": p["tmin_c"], "rh": p["rh_pct"], "gwr": p["gwr"]}
        bad = []
        for col, (lo, hi) in bounds.items():
            v = case.get(col)
            if is_missing(v):
                continue
            n_present += 1
            if v < lo or v > hi:
                bad.append(f"{col}={v:g} (allowed {lo}-{hi})")
        t, tx, tn = case.get("t2m"), case.get("tmax"), case.get("tmin_winter")
        if not any(is_missing(v) for v in (t, tx)) and tx < t - 1:
            bad.append(f"maximum temperature {tx:.1f} C below mean {t:.1f} C")
        if not any(is_missing(v) for v in (tn, tx)) and tn > tx:
            bad.append(f"minimum temperature {tn:.1f} C above maximum {tx:.1f} C")
        rs, ra = case.get("rain_season_mm"), case.get("rain_annual_mm")
        partial = not is_missing(case.get("rain_annual_partial")) and case.get("rain_annual_partial") == 1
        if not any(is_missing(v) for v in (rs, ra)) and case.get("window") != "RB" and not partial and rs > 1.05 * ra + 10:
            bad.append(f"season rainfall {rs:.0f} mm exceeds annual {ra:.0f} mm")
        if bad:
            flags.append("IMPOSSIBLE_WEATHER_INPUT")
            items.append(Evidence("plausibility", "plausibility", 0.0, CRITICAL,
                                  "Physically impossible weather input: " + "; ".join(bad) + ".",
                                  value=len(bad), source="physical limits", weight=2.0))
        elif n_present:
            items.append(Evidence("plausibility", "plausibility", 1.0, OK, "All weather inputs are physically plausible.",
                                  source="physical limits"))

        # ---------------------------------------------------------------- 2. IMD vs NASA agreement
        nasa = case.get("nasa_prec_season")
        if not is_missing(rs) and not is_missing(nasa) and rs >= 0 and nasa >= 0:
            ratio = (rs + 20) / (nasa + 20)
            r = max(ratio, 1 / ratio)
            lim = self.source_ratio_limit
            s = ramp_down(r, lim, 2.5 * lim)
            sev = WARNING if r > lim else OK
            if r > lim:
                flags.append("RAINFALL_SOURCES_DISAGREE")
            items.append(Evidence("source_agreement", "plausibility", s, sev,
                                  f"IMD rainfall {rs:.0f} mm vs. NASA POWER {nasa:.0f} mm for the same season "
                                  f"(ratio x{r:.1f}).", value=round(r, 2), expected=f"ratio <= x{lim:.1f}",
                                  source="IMD + NASA POWER"))

        # ---------------------------------------------------------------- 3. anomalies vs. local climate
        zs = {c: self._z(case, c) for c in CLIM_COLS}
        zs = {c: z for c, z in zs.items() if z is not None}
        if zs:
            worst_c = max(zs, key=lambda c: abs(zs[c]))
            zw = zs[worst_c]
            s = ramp_down(abs(zw), 3.0, 8.0)
            if abs(zw) > 6:
                sev = CRITICAL; flags.append("IMPLAUSIBLE_WEATHER_ANOMALY")
            elif abs(zw) > 3.5:
                sev = WARNING; flags.append("EXTREME_WEATHER_ANOMALY")
            elif abs(zw) > 2:
                sev = INFO
            else:
                sev = OK
            txt = ", ".join(f"{c} {z:+.1f}" for c, z in zs.items())
            items.append(Evidence("anomaly", "condition", s, sev,
                                  f"Departure from this state's normal for the season (z): {txt}.",
                                  value=round(zw, 2), expected="|z| <= 3", source="NASA POWER climatology (training years)"))

        # ---------------------------------------------------------------- 4. rainfall category & stress
        stress, stress_txt = 0.0, []
        dep, normal = case.get("rain_dep_pct"), case.get("rain_normal_mm")
        d = rainfed_dependency(case["crop"], case.get("state", ""), self.cfg) if case.get("crop") in self.cfg["crops"] else 0.5
        if not is_missing(dep) and not is_missing(normal) and normal >= 50 and case.get("window") in MONSOON_WINDOWS:
            if dep <= -60:
                cat = "large deficient"
            elif dep <= -20:
                cat = "deficient"
            elif dep < 20:
                cat = "normal"
            elif dep < 60:
                cat = "excess"
            else:
                cat = "large excess"
            drought = ramp_up(-dep, 20, 60) * d
            if drought > 0:
                stress = max(stress, drought); stress_txt.append(f"rainfall {cat} ({dep:+.0f}%)")
                flags.append("DROUGHT")
            if dep >= 60:
                flags.append("EXCESS_RAIN")
            sev = WARNING if cat in ("large deficient", "large excess") else (INFO if cat != "normal" else OK)
            items.append(Evidence("rainfall_category", "condition", 1.0 - 0.5 * ramp_up(abs(dep), 20, 80), sev,
                                  f"Season rainfall is {cat} ({dep:+.0f}% vs. the 1961-2010 normal of {normal:.0f} mm).",
                                  value=round(dep, 1), expected="-19% to +19% (IMD normal)", source="IMD"))
        if zs.get("tmax") is not None and zs["tmax"] > 1.5:
            heat = ramp_up(zs["tmax"], 1.5, 3.0)
            stress = max(stress, heat); stress_txt.append(f"heat (+{zs['tmax']:.1f} sigma)")
            flags.append("HEAT_STRESS")
        if zs.get("gwr") is not None and zs["gwr"] < -1.5:
            dry = ramp_up(-zs["gwr"], 1.5, 3.0) * d
            if dry > 0:
                stress = max(stress, dry); stress_txt.append(f"dry soil ({zs['gwr']:.1f} sigma)")
                flags.append("SOIL_MOISTURE_DEFICIT")

        # ---------------------------------------------------------------- 5. weather response direction
        y, y_cf, y_mod = case.get("y_pred"), case.get("y_cf_normal"), case.get("y_model")
        weather_free = (not is_missing(y_cf) and not is_missing(y_mod) and abs(y_cf - y_mod) <= 1e-9 * max(1.0, abs(y_mod)))
        if stress >= 0.25 and weather_free and not is_missing(y) and abs(y - y_mod) <= 1e-9 * max(1.0, abs(y_mod)):
            # v2.2: the predictor does not use weather, so there is no weather response to check. A stressful season
            # is reported to the reviewer; it is not treated as evidence that the prediction is wrong.
            items.append(Evidence("weather_response", "consistency", 1.0, INFO,
                                  f"Stress this season: {', '.join(stress_txt)}. The v2.2 predictor uses recent official "
                                  "yields only, so this stress is NOT reflected in the prediction; a reviewer may expect "
                                  "a lower yield.", value=0.0, expected="(not checked: weather-free predictor)",
                                  source="IMD rainfall (observed)", weight=0.0))
        elif stress >= 0.25 and not is_missing(y) and not is_missing(y_cf) and y_cf > 0:
            delta = y / y_cf - 1
            # no penalty if the model lowers its prediction by >= 5% under stress; full penalty
            # (scaled by stress) if it raises it by 25% or more
            s = 1.0 - stress * ramp_up(delta, -0.05, 0.25)
            sev = WARNING if s < 0.6 else (INFO if s < 1 else OK)
            if s < 0.6:
                flags.append("WRONG_DIRECTION_WEATHER_RESPONSE")
            items.append(Evidence("weather_response", "consistency", s, sev,
                                  f"Stress this season: {', '.join(stress_txt)}. The model predicts {100*delta:+.0f}% "
                                  f"vs. the same case under normal weather.",
                                  value=round(delta, 3), expected="a lower prediction (<= -5%) when the season is stressful",
                                  source="model counterfactual + agronomy", weight=2.0))

        rep = self.finish(self.name, items, 1.0 if n_present >= 4 else n_present / 4, flags)
        rep.extras["stress_index"] = stress
        rep.extras["stress_reasons"] = ", ".join(stress_txt)
        return rep

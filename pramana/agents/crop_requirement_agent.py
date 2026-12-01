"""Crop Requirement Agent - do the conditions meet what THIS CROP needs, and is the
predicted yield compatible with those conditions?

Evidence source: agronomic requirement ranges (FAO ECOCROP), heat thresholds from the
literature, Indian irrigation coverage (DES) and crop-level yield ceilings
(configs/crop_requirements.yaml). It does not look at local history.

Checks
  season               is the crop normally grown in this season?
  temperature          season mean temperature vs. ECOCROP optimal/absolute range
  terminal_heat        (rabi window) Feb-Mar maximum temperature vs. crop heat threshold
  frost                (rabi window, frost-sensitive crops) winter minimum vs. killing temp.
  water                annual rainfall vs. ECOCROP minimum, discounted by irrigation
                       (a 95%-irrigated crop is not water-limited by low rainfall)
  yield_ceiling        candidate vs. the highest plausible state-average yield (critical above)
  suitability_vs_yield a top-percentile yield needs favourable conditions: if conditions
                       are poor, a very high prediction is inconsistent
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from pramana import config as C
from pramana.agents.base import (CRITICAL, INFO, OK, WARNING, Agent, AgentReport, Evidence, is_missing,
                                 rainfed_dependency, ramp_down, ramp_up, severity_from_score, trapezoid,
                                 weighted_geomean)

FROST_SENSITIVE = {"Potato", "Sweet potato", "Cassava"}


class CropRequirementAgent(Agent):
    name = "crop_requirement"

    def __init__(self, crop_cfg: dict | None = None):
        self.cfg = crop_cfg or C.crop_config()

    def fit(self, history: pd.DataFrame) -> "CropRequirementAgent":
        # national yield distribution per crop -> percentile of a candidate yield
        self.dist_ = {c: np.sort(g["yield_t_ha"].to_numpy()) for c, g in history.groupby("crop")}
        return self

    ESTABLISHED_MIN_RECORDS = 3      # earlier reported records (within 5 years) that make a crop-state-season "established"
    demote_when_established = False  # v1 behaviour; the v2 pipeline sets True (DEVELOPMENT_LOG Phase 4)

    def _percentile(self, crop: str, y: float) -> float:
        d = self.dist_.get(crop)
        if d is None or len(d) == 0:
            return 0.5
        return float(np.searchsorted(d, y, side="right") / len(d))

    def check(self, case: dict) -> AgentReport:
        crop = case["crop"]
        if crop not in self.cfg["crops"]:
            return AgentReport(self.name, None, 0.0, [Evidence("crop_known", "condition", 1.0, INFO,
                                                               f"No requirement data for {crop} - agent abstains.")])
        cc = self.cfg["crops"][crop]
        eco = cc["ecocrop"]
        y = case.get("y_pred")
        items, flags, cond = [], [], []
        window = case.get("window")

        # 1. season
        st = cc["season_status"]
        season = case.get("season")
        if season in st["primary"]:
            s, sev, msg = 1.0, OK, f"{season} is a main season for {crop}."
        elif season in st["secondary"]:
            s, sev, msg = 0.75, INFO, f"{season} is a minor season for {crop}."
        else:
            s, sev, msg = 0.15, WARNING, f"{crop} is not normally grown in the {season} season."
            flags.append("SEASON_MISMATCH")
        items.append(Evidence("season", "condition", s, sev, msg, value=season,
                              expected=f"main: {', '.join(st['primary'])}", source="Indian crop calendar"))
        cond.append(s)

        # 2. season mean temperature (ECOCROP)
        t = case.get("t2m")
        if not is_missing(t):
            s = trapezoid(t, eco["TMIN"], eco["TOPMN"], eco["TOPMX"], eco["TMAX"])
            established = (getattr(self, "demote_when_established", False)
                           and not is_missing(case.get("n_prev")) and case.get("n_prev", 0) >= self.ESTABLISHED_MIN_RECORDS)
            if (t > eco["TMAX"] + 3 or t < eco["TMIN"] - 3) and established:
                # v2: the crop has been grown and reported in this state and season in recent years, so the
                # season-window temperature cannot mean "impossible"; most often the APY season label and the
                # weather window disagree (e.g. Odisha 'Summer' wheat). Reported as a WARNING, not a veto.
                sev = WARNING; flags.append("OUTSIDE_CROP_TEMPERATURE_LIMITS_ESTABLISHED")
                msg = (f"Season-window mean temperature {t:.1f} C is outside {crop}'s ECOCROP limits, but the crop has "
                       f"been reported here in {int(case['n_prev'])} recent seasons - the season window may not match.")
            elif t > eco["TMAX"] + 3 or t < eco["TMIN"] - 3:
                sev = CRITICAL; flags.append("OUTSIDE_CROP_TEMPERATURE_LIMITS")
                msg = f"Season mean temperature {t:.1f} C is far outside the range {crop} can grow in."
            else:
                sev = severity_from_score(s, warn_below=0.25)
                msg = f"Season mean temperature {t:.1f} C (optimal {eco['TOPMN']}-{eco['TOPMX']} C)."
            items.append(Evidence("temperature", "condition", s, sev, msg, value=t,
                                  expected=f"optimal {eco['TOPMN']}-{eco['TOPMX']} C, limits {eco['TMIN']}-{eco['TMAX']} C",
                                  source="FAO ECOCROP"))
            cond.append(s)

        # 3. terminal heat (rabi window: Feb-Mar maximum temperature)
        tx = case.get("tmax")
        if window == "RB" and not is_missing(tx):
            thr = cc["heat_threshold_tmax"]
            s = ramp_down(tx, thr, thr + 8)
            if getattr(self, "heat_advisory_only", False):
                # v2.2: the literature thresholds refer to daily / hourly maximum temperature or degree-days at a
                # growth stage; the only temperature input is a monthly-extreme Feb-Mar value, and 5 of the 8 crop
                # thresholds are not supported by their sources (AGRONOMIC_THRESHOLD_REGISTER.csv AGR-033..040).
                # The check is shown as advisory evidence and never changes the score or the decision.
                items.append(Evidence("terminal_heat", "condition", 1.0, INFO,
                                      f"Advisory: Feb-Mar monthly-extreme maximum temperature {tx:.1f} C (literature "
                                      f"daily threshold {thr} C is not directly comparable).", value=tx,
                                      expected=f"<= {thr} C (daily Tmax; advisory only)", source="heat-stress literature",
                                      weight=0.0))
                if tx > thr:
                    flags.append("TERMINAL_HEAT_ADVISORY")
            else:
                sev = WARNING if tx > thr + 4 else (INFO if tx > thr else OK)
                if tx > thr:
                    flags.append("TERMINAL_HEAT")
                items.append(Evidence("terminal_heat", "condition", s, sev,
                                      f"Feb-Mar maximum temperature {tx:.1f} C (stress above {thr} C).",
                                      value=tx, expected=f"<= {thr} C", source="heat-stress literature"))
                cond.append(s)

        # 4. frost (rabi window, frost-sensitive crops)
        tn = case.get("tmin_winter")
        if window == "RB" and crop in FROST_SENSITIVE and eco.get("KTMP") is not None and not is_missing(tn):
            k = eco["KTMP"]
            s = ramp_up(tn, k - 4, k + 2)
            sev = WARNING if tn < k - 2 else (INFO if tn < k + 2 else OK)
            if tn < k:
                flags.append("FROST_RISK")
            items.append(Evidence("frost", "condition", s, sev,
                                  f"Winter minimum temperature {tn:.1f} C (killing temperature {k} C).",
                                  value=tn, expected=f"> {k + 2} C", source="FAO ECOCROP"))
            cond.append(s)

        # 5. water (annual rainfall vs. ECOCROP minimum, discounted by irrigation)
        rain = case.get("rain_annual_mm")
        if not is_missing(rain):
            mu = ramp_up(rain, eco["RMIN"], eco["ROPMN"])
            d = rainfed_dependency(crop, case.get("state", ""), self.cfg)
            s = 1 - d * (1 - mu)
            sev = WARNING if s < 0.5 else (INFO if s < 0.9 else OK)
            if s < 0.5:
                flags.append("WATER_LIMITED")
            items.append(Evidence("water", "condition", s, sev,
                                  f"Annual rainfall {rain:.0f} mm (ECOCROP optimum from {eco['ROPMN']} mm); "
                                  f"about {100*(1-d):.0f}% of this crop is irrigated.",
                                  value=rain, expected=f">= {eco['ROPMN']} mm or irrigated",
                                  source="FAO ECOCROP + DES irrigation statistics"))
            cond.append(s)

        # 6. yield ceiling (output plausibility)
        if not is_missing(y):
            ceil = cc["yield_ceiling_t_ha"]
            s = ramp_down(y / ceil, 0.8, 1.2)
            if y > ceil:
                sev = CRITICAL; flags.append("ABOVE_CROP_YIELD_CEILING")
            elif y > 0.8 * ceil:
                sev = WARNING
            elif y < cc["plausible_min_t_ha"]:
                s, sev = 0.3, WARNING
                flags.append("NEAR_ZERO_YIELD")
            else:
                sev = OK
            items.append(Evidence("yield_ceiling", "consistency", s, sev,
                                  f"Predicted {y:.2f} t/ha vs. the highest plausible state-average {ceil} t/ha.",
                                  value=y, expected=f"{cc['plausible_min_t_ha']}-{ceil} t/ha", source="crop yield ceilings",
                                  weight=2.0))

            # 7. suitability vs. yield: very high yield needs favourable conditions
            suit = weighted_geomean(cond, [1.0] * len(cond)) if cond else 1.0
            pct = self._percentile(crop, y)
            allowed = 0.25 + 0.75 * suit
            s = 1.0 if pct <= allowed else max(0.0, 1.0 - (pct - allowed) / 0.4)
            sev = WARNING if s < 0.5 else (INFO if s < 1 else OK)
            if s < 0.5:
                flags.append("HIGH_YIELD_UNDER_POOR_CONDITIONS")
            items.append(Evidence("suitability_vs_yield", "consistency", s, sev,
                                  f"Conditions suitability {suit:.2f}; predicted yield is at the "
                                  f"{100*pct:.0f}th percentile of {crop} yields in India.",
                                  value=round(pct, 3), expected=f"percentile <= {100*allowed:.0f} for this suitability",
                                  source="ECOCROP suitability + national yield distribution", weight=2.0))

        rep = self.finish(self.name, items, 1.0, flags)
        rep.extras["condition_suitability"] = weighted_geomean(cond, [1.0] * len(cond)) if cond else None
        return rep

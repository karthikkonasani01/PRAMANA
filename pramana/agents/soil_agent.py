"""Soil Agent - is the soil plausible and suitable for this crop, and is the
predicted yield compatible with the soil's limitations?

Evidence source: ISRIC SoilGrids (0-30 cm state averages: pH, organic carbon, total N,
texture), NASA POWER root-zone soil wetness, or a field soil test supplied by the user
(Soil Health Card values: pH, OC %, available N/P/K kg/ha, moisture).

State-average SoilGrids values are coarse, modelled evidence, so the agent's confidence
is capped at 0.5 for them; a field test gives full confidence.

Checks
  plausibility      physically possible soil values (critical if not)
  ph                pH vs. the crop's ECOCROP optimal/absolute range (critical far outside)
  fertility         organic carbon and available N/P/K vs. Indian soil-test ratings
  moisture          root-zone wetness (dry or waterlogged), discounted by irrigation
  soil_vs_yield     a top-percentile yield on a clearly limiting soil is inconsistent
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from pramana import config as C
from pramana.agents.base import (CRITICAL, INFO, OK, WARNING, Agent, AgentReport, Evidence, is_missing,
                                 rainfed_dependency, ramp_up, severity_from_score, trapezoid, weighted_geomean)


class SoilAgent(Agent):
    name = "soil"

    def __init__(self, crop_cfg: dict | None = None):
        self.cfg = crop_cfg or C.crop_config()

    def fit(self, history: pd.DataFrame) -> "SoilAgent":
        self.dist_ = {c: np.sort(g["yield_t_ha"].to_numpy()) for c, g in history.groupby("crop")}
        return self

    @staticmethod
    def _rating(v: float, low: float, high: float) -> tuple[float, str]:
        if v < low:
            return 0.7, "low"
        if v <= high:
            return 0.9, "medium"
        return 1.0, "high"

    def check(self, case: dict) -> AgentReport:
        crop = case["crop"]
        if crop not in self.cfg["crops"]:
            return AgentReport(self.name, None, 0.0)
        eco = self.cfg["crops"][crop]["ecocrop"]
        rat = self.cfg["soil_fertility_ratings"]
        p = self.cfg["plausibility"]
        field_test = case.get("soil_source") == "field_test"
        items, flags, cond = [], [], []
        present, expected_fields = 0, 4

        ph, oc = case.get("soil_ph"), case.get("soil_oc_pct")
        clay, sand, gwr = case.get("soil_clay_pct"), case.get("soil_sand_pct"), case.get("gwr")

        # 1. plausibility
        bad = []
        for name, v, (lo, hi) in [("pH", ph, p["soil_ph"]), ("organic carbon %", oc, p["soil_oc_pct"]),
                                  ("clay %", clay, p["soil_clay_pct"]), ("sand %", sand, p["soil_sand_pct"])]:
            if not is_missing(v) and (v < lo or v > hi):
                bad.append(f"{name}={v:g} (allowed {lo}-{hi})")
        if not is_missing(clay) and not is_missing(sand) and clay + sand > 100.5:
            bad.append(f"clay + sand = {clay + sand:.0f}% > 100%")
        for nut in ("avail_N_kg_ha", "avail_P_kg_ha", "avail_K_kg_ha"):
            v = case.get(nut)
            if not is_missing(v) and v < 0:
                bad.append(f"{nut}={v:g} < 0")
        if bad:
            flags.append("IMPOSSIBLE_SOIL_INPUT")
            items.append(Evidence("plausibility", "plausibility", 0.0, CRITICAL,
                                  "Physically impossible soil input: " + "; ".join(bad) + ".", source="physical limits",
                                  weight=2.0))

        # 2. pH suitability
        if not is_missing(ph):
            present += 1
            s = trapezoid(ph, eco["PHMIN"], eco["PHOPMN"], eco["PHOPMX"], eco["PHMAX"])
            if ph < eco["PHMIN"] - 1 or ph > eco["PHMAX"] + 1:
                sev = CRITICAL; flags.append("PH_OUTSIDE_CROP_LIMITS")
            else:
                sev = severity_from_score(s, warn_below=0.25)
                if s < 0.5:
                    flags.append("PH_STRESS")
            items.append(Evidence("ph", "condition", s, sev, f"Soil pH {ph:.1f} (optimal {eco['PHOPMN']}-{eco['PHOPMX']}).",
                                  value=ph, expected=f"optimal {eco['PHOPMN']}-{eco['PHOPMX']}, limits {eco['PHMIN']}-{eco['PHMAX']}",
                                  source="FAO ECOCROP"))
            cond.append(s)

        # 3. fertility (organic carbon always; N/P/K only from a field test)
        fert = []
        if not is_missing(oc) and oc >= 0:
            present += 1
            s, lvl = self._rating(oc, rat["organic_carbon_pct"]["low"], rat["organic_carbon_pct"]["high"])
            fert.append((s, f"organic carbon {oc:.2f}% ({lvl})"))
        for key, label in [("avail_N_kg_ha", "N"), ("avail_P_kg_ha", "P"), ("avail_K_kg_ha", "K")]:
            v = case.get(key)
            if not is_missing(v) and v >= 0:
                r = rat[f"available_{label}_kg_ha"]
                s, lvl = self._rating(v, r["low"], r["high"])
                fert.append((s, f"available {label} {v:.0f} kg/ha ({lvl})"))
        if fert:
            s = float(np.mean([f[0] for f in fert]))
            sev = INFO if s < 0.9 else OK
            if any(f[0] <= 0.7 for f in fert):
                flags.append("LOW_FERTILITY")
            items.append(Evidence("fertility", "condition", s, sev, "Soil fertility: " + ", ".join(f[1] for f in fert) + ".",
                                  value=round(s, 2), expected="medium or high (Indian soil-test ratings)",
                                  source="Soil Health Card ratings (Rajendiran et al. 2020)"))
            cond.append(s)

        # 4. moisture (root-zone wetness 0-1), discounted by irrigation
        if not is_missing(gwr) and 0 <= gwr <= 1:
            present += 1
            d = rainfed_dependency(crop, case.get("state", ""), self.cfg)
            dry_full = 0.45 if crop == "Rice" else 0.35
            mu_dry = ramp_up(gwr, dry_full - 0.12, dry_full)
            mu_wet = 1.0 if crop == "Rice" else 1.0 - 0.6 * ramp_up(gwr, 0.88, 0.97)
            mu = min(mu_dry, mu_wet)
            s = 1 - d * (1 - mu)
            sev = WARNING if s < 0.5 else (INFO if s < 0.9 else OK)
            if mu_dry < 1 and s < 0.9:
                flags.append("DRY_ROOT_ZONE")
            if mu_wet < 1 and s < 0.9:
                flags.append("WATERLOGGING_RISK")
            items.append(Evidence("moisture", "condition", s, sev,
                                  f"Root-zone soil wetness {gwr:.2f} (0 = dry, 1 = saturated).",
                                  value=gwr, expected=f">= {dry_full:.2f}", source="NASA POWER GWETROOT"))
            cond.append(s)

        if not is_missing(clay) and not is_missing(sand):
            present += 1

        # 5. soil limitation vs. yield
        y = case.get("y_pred")
        if cond and not is_missing(y):
            suit = weighted_geomean(cond, [1.0] * len(cond))
            d = self.dist_.get(crop)
            pct = float(np.searchsorted(d, y, side="right") / len(d)) if d is not None and len(d) else 0.5
            allowed = 0.25 + 0.75 * suit
            s = 1.0 if (suit >= 0.6 or pct <= allowed) else max(0.0, 1.0 - (pct - allowed) / 0.4)
            sev = WARNING if s < 0.5 else (INFO if s < 1 else OK)
            if s < 0.5:
                flags.append("HIGH_YIELD_ON_LIMITING_SOIL")
            items.append(Evidence("soil_vs_yield", "consistency", s, sev,
                                  f"Soil suitability {suit:.2f}; predicted yield at the {100*pct:.0f}th percentile.",
                                  value=round(pct, 3), expected="no top-percentile yield on a limiting soil",
                                  source="soil suitability + national yield distribution", weight=2.0))

        cap = 1.0 if field_test else 0.5
        rep = self.finish(self.name, items, cap * min(1.0, present / expected_fields), flags)
        rep.extras["soil_source"] = "field test" if field_test else "SoilGrids state average"
        return rep

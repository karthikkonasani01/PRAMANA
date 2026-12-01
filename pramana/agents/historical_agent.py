"""Historical Evidence Agent - is the predicted yield inside what this crop has
actually achieved in this state and season?

Evidence source: past official yields (data.gov.in APY) for the same crop-state-season,
using ONLY years before the year being predicted and never the test years.

Checks
  trend_consistency  robust (Theil-Sen) trend of log-yield over the past years; the
                     candidate's deviation is expressed as a robust z-score (MAD-based).
                     |z| <= 2 fine, warning > 3.5 (never a veto: trends can break).
  volatility         how much this series swings year to year (volatile = less trustworthy)
  envelope           candidate vs. the historical min/max of the series
                     (critical beyond 2.5x the max or below 0.25x the min).
  year_on_year       candidate vs. the last observed yield (within 3 years).

Reconciliation (pramana/pipeline.py): when the Weather agent finds a stressful season, the trend
and year-on-year checks are re-judged against an expectation shifted by the model's own estimate
of the weather effect, so a correct low prediction in a drought is not held against it.

The anomaly score reported on slide 8 is |z|.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import theilslopes

from pramana.agents.base import CRITICAL, INFO, OK, WARNING, Agent, AgentReport, Evidence, is_missing, ramp_down


class HistoricalEvidenceAgent(Agent):
    name = "historical"

    # decision constants (register AGR-126 and the envelope rows); class attributes so that the v2.2 sensitivity
    # analysis (scripts/24_v22_sensitivity.py) can vary them; defaults are the v2.1 values
    Z_WARN = 3.5
    ENVELOPE_HI = 2.5
    ENVELOPE_LO = 0.25

    def __init__(self, min_years_full: int = 8, sigma_floor: float = 0.06):
        self.min_years_full = min_years_full
        self.sigma_floor = sigma_floor          # 6% minimum spread in log-space

    use_district = True

    def fit(self, history: pd.DataFrame, district: pd.DataFrame | None = None) -> "HistoricalEvidenceAgent":
        """`history`: past state records (train + validation years); `district`: the district records
        behind them (data.gov.in APY). Test years must not be included in either."""
        h = history[["crop", "state", "season", "year", "yield_t_ha"]].dropna()
        self.district_ = {}
        if district is not None:
            last = int(h["year"].max())
            dd = district[district["year"] <= last]
            self.district_ = {k: g for k, g in dd.groupby(["state", "crop", "season"])}
        self.series_ = {k: g.sort_values("year")[["year", "yield_t_ha"]].to_numpy() for k, g in h.groupby(["crop", "state", "season"])}
        self.crop_state_ = {k: g["yield_t_ha"].to_numpy() for k, g in h.groupby(["crop", "state"])}
        self.crop_ = {k: g["yield_t_ha"].to_numpy() for k, g in h.groupby("crop")}
        return self

    # ------------------------------------------------------------------
    def _reference(self, case: dict):
        """Return (expected_log_yield, sigma_log, n_years, label, series_or_None)."""
        key = (case["crop"], case["state"], case["season"])
        s = self.series_.get(key)
        if s is not None:
            s = s[s[:, 0] < case["year"]]
        if s is not None and len(s) >= 3:
            yrs, ly = s[:, 0], np.log(s[:, 1])
            if len(s) >= 5:
                slope, intercept, _, _ = theilslopes(ly, yrs)
                fitted = intercept + slope * yrs
                exp_log = intercept + slope * case["year"]
            else:
                fitted = np.full_like(ly, np.median(ly))
                exp_log = float(np.median(ly))
            resid = ly - fitted
            sigma = max(1.4826 * float(np.median(np.abs(resid - np.median(resid)))), self.sigma_floor)
            if len(s) < 5:
                sigma = max(sigma, 0.15)
            return exp_log, sigma, len(s), "same crop-state-season", s
        # fallbacks with wide uncertainty
        cs = self.crop_state_.get((case["crop"], case["state"]))
        if cs is not None and len(cs) >= 3:
            l = np.log(cs)
            return float(np.median(l)), max(float(np.std(l)), 0.25), len(cs), "same crop-state, other seasons", None
        c = self.crop_.get(case["crop"])
        if c is not None and len(c) >= 3:
            l = np.log(c)
            return float(np.median(l)), max(float(np.std(l)), 0.4), len(c), "crop, all of India", None
        return None

    # ------------------------------------------------------------------ evidence builders
    @staticmethod
    def trend_evidence(y, exp_log, sigma, n, label, weather_effect: float = 0.0, why: str = ""):
        """Robust z of the candidate against the trend. `weather_effect` (log scale) shifts the
        expectation when another agent has shown that this season's weather moves yields."""
        exp_log = exp_log + weather_effect
        expected = math.exp(exp_log)
        z = (math.log(y) - exp_log) / sigma
        s_trend = ramp_down(abs(z), 2.0, 7.0)
        # A trend deviation is statistical evidence (structural breaks happen), so it can warn
        # but never veto; the hard veto is the envelope check.
        flags = []
        if abs(z) > 6:
            sev = WARNING; flags.append("FAR_FROM_HISTORICAL_TREND")
        elif abs(z) > HistoricalEvidenceAgent.Z_WARN:
            sev = WARNING; flags.append("UNUSUAL_VS_HISTORY")
        elif abs(z) > 2:
            sev = INFO
        else:
            sev = OK
        basis = f"the {label} trend" + (f", adjusted {100 * (math.exp(weather_effect) - 1):+.0f}% for {why}" if weather_effect else "")
        item = Evidence(
            "trend_consistency", "consistency", s_trend, sev,
            f"Predicted {y:.2f} t/ha vs. expected {expected:.2f} t/ha from {basis} ({n} past years); robust z = {z:+.1f}.",
            value=round(z, 2), expected=f"|z| <= 2 (expected {expected:.2f} t/ha, spread {100*(math.exp(sigma)-1):.0f}%)",
            source="data.gov.in crop statistics" + (" + Weather agent" if weather_effect else ""), weight=2.0)
        return item, flags, z

    @staticmethod
    def district_evidence(y, exp_log, n_districts, coverage, weather_effect: float = 0.0, why: str = ""):
        """Candidate vs. the bottom-up expectation from the state's own districts: each district's recent
        level and trend, weighted by its latest area share. Robust to districts entering or leaving."""
        exp_log = exp_log + weather_effect
        expected = math.exp(exp_log)
        dev = math.log(y) - exp_log
        s_d = ramp_down(abs(dev), math.log(1.15), math.log(1.8))
        flags = []
        if abs(dev) > math.log(1.5):
            sev = WARNING; flags.append("FAR_FROM_DISTRICT_EXPECTATION")
        elif abs(dev) > math.log(1.15):
            sev = INFO
        else:
            sev = OK
        adj = f", adjusted {100 * (math.exp(weather_effect) - 1):+.0f}% for {why}" if weather_effect else ""
        item = Evidence(
            "district_consistency", "consistency", s_d, sev,
            f"Predicted {y:.2f} t/ha vs. {expected:.2f} t/ha expected from the state's {n_districts} growing districts"
            f"{adj} ({100 * (math.exp(dev) - 1):+.0f}%).",
            value=round(dev, 3), expected=f"within ±15% of {expected:.2f} t/ha ({100 * coverage:.0f}% of the area has district history)",
            source="data.gov.in district crop statistics" + (" + Weather agent" if weather_effect else ""), weight=2.0)
        return item, flags

    def _district_reference(self, case: dict):
        from pramana.data.district import bottom_up_from_group
        g = self.district_.get((case["state"], case["crop"], case["season"])) if self.use_district else None
        if g is None:
            return None
        return bottom_up_from_group(g, int(case["year"]), int(case["year"]) - 1)

    @staticmethod
    def yoy_evidence(y, last_y, last_year, weather_effect: float = 0.0):
        r = y / last_y / math.exp(weather_effect)
        s_yoy = ramp_down(max(r, 1 / r), 1.5, 3.5)
        sev = WARNING if s_yoy < 0.5 else (INFO if s_yoy < 1 else OK)
        flags = ["ABRUPT_CHANGE_VS_LAST_YEAR"] if sev == WARNING else []
        note = f" after allowing {100 * (math.exp(weather_effect) - 1):+.0f}% for this season's weather" if weather_effect else ""
        item = Evidence(
            "year_on_year", "consistency", s_yoy, sev,
            f"{100*(y / last_y - 1):+.0f}% vs. the last reported yield ({last_y:.2f} t/ha in {last_year}){note}.",
            value=round(r, 3), expected="within x0.67-x1.5 of last year", source="data.gov.in crop statistics")
        return item, flags

    # ------------------------------------------------------------------ cross-agent reconciliation
    def apply_weather_effect(self, rep: AgentReport, y: float, effect: float, why: str) -> AgentReport:
        """Re-judge the trend and year-on-year checks against a weather-adjusted expectation.

        Called by the pipeline only when the Weather agent has evidence of a stressful season.
        The shift works both ways: a low yield in a drought becomes expected, while a bumper
        claim in the same drought moves further from what history and weather allow."""
        ex = rep.extras
        if rep.abstained or "trend_log_expected" not in ex:
            return rep
        items, flags = [], [f for f in rep.flags if f not in
                            ("FAR_FROM_HISTORICAL_TREND", "UNUSUAL_VS_HISTORY", "ABRUPT_CHANGE_VS_LAST_YEAR",
                             "FAR_FROM_DISTRICT_EXPECTATION")]
        for e in rep.evidence:
            if e.check == "trend_consistency":
                e, f, z = self.trend_evidence(y, ex["trend_log_expected"], ex["trend_sigma"], ex["history_years"],
                                              ex["reference"], effect, why)
                flags += f
                ex["anomaly_score_abs_z"] = abs(z)
                ex["expected_yield_t_ha"] = math.exp(ex["trend_log_expected"] + effect)
            elif e.check == "district_consistency" and ex.get("district_expected_t_ha"):
                e, f = self.district_evidence(y, math.log(ex["district_expected_t_ha"]), ex["district_n"],
                                              ex["district_coverage"], effect, why)
                flags += f
            elif e.check == "year_on_year" and "last_yield_t_ha" in ex:
                e, f = self.yoy_evidence(y, ex["last_yield_t_ha"], ex["last_year"], effect)
                flags += f
            items.append(e)
        new = self.finish(self.name, items, rep.confidence, flags)
        new.extras = {**ex, "weather_effect_pct": 100 * (math.exp(effect) - 1)}
        return new

    def check(self, case: dict) -> AgentReport:
        y = case.get("y_pred")
        items, flags = [], []
        if is_missing(y) or y <= 0:
            items.append(Evidence("candidate_valid", "plausibility", 0.0, CRITICAL,
                                  f"Candidate yield {y} is missing, zero or negative.", value=y))
            return AgentReport(self.name, 0.0, 1.0, items, ["INVALID_CANDIDATE"])

        ref = self._reference(case)
        if ref is None:
            return AgentReport(self.name, None, 0.0, [Evidence("history_available", "condition", 1.0, INFO,
                                                               "No yield history for this crop - agent abstains.")], [])
        exp_log, sigma, n, label, series = ref
        exact = label == "same crop-state-season"
        confidence = min(1.0, n / self.min_years_full) * (1.0 if exact else 0.35)
        expected = math.exp(exp_log)

        # 1. trend consistency (robust z-score in log space)
        trend_item, trend_flags, z = self.trend_evidence(y, exp_log, sigma, n, label)
        items.append(trend_item); flags += trend_flags

        # 1b. the same question at district resolution (bottom-up from the state's districts)
        dref = self._district_reference(case) if exact else None
        if dref is not None:
            d_item, d_flags = self.district_evidence(y, math.log(dref[0]), dref[1], dref[2])
            items.append(d_item); flags += d_flags

        # 2. volatility of the history itself: a series that swings a lot is harder to predict
        s_vol = ramp_down(sigma, 0.12, 0.60)
        sev = WARNING if s_vol < 0.5 else (INFO if s_vol < 1 else OK)
        if sev == WARNING:
            flags.append("VOLATILE_HISTORY")
        items.append(Evidence(
            "historical_volatility", "condition", s_vol, sev,
            f"Year-to-year spread of this yield series is about {100*(math.exp(sigma)-1):.0f}%.",
            value=round(sigma, 3), expected="spread <= 13%", source="data.gov.in crop statistics"))

        # 3. historical envelope
        if series is not None:
            lo, hi = float(series[:, 1].min()), float(series[:, 1].max())
            ratio_hi, ratio_lo = y / hi, y / lo
            if ratio_hi > 1:
                s_env = ramp_down(ratio_hi, 1.15, 2.5)
            elif ratio_lo < 1:
                s_env = ramp_down(1 / ratio_lo, 1.15, 4.0)
            else:
                s_env = 1.0
            if (ratio_hi > self.ENVELOPE_HI or ratio_lo < self.ENVELOPE_LO) and n >= 5:
                sev = CRITICAL; flags.append("OUTSIDE_HISTORICAL_ENVELOPE")
            elif ratio_hi > 1.5 or ratio_lo < 0.5:
                sev = WARNING
            elif s_env < 1:
                sev = INFO
            else:
                sev = OK
            rng_txt = f"past range {lo:.2f}-{hi:.2f} t/ha"
            if y > hi:
                env_msg = (f"Predicted {y:.2f} t/ha is {ratio_hi:.1f}x the highest yield ever reported here ({rng_txt})."
                           if ratio_hi >= 1.15 else
                           f"Predicted {y:.2f} t/ha is just above the highest yield ever reported here ({rng_txt}).")
            elif y < lo:
                env_msg = (f"Predicted {y:.2f} t/ha is only {100 * ratio_lo:.0f}% of the lowest yield ever reported here ({rng_txt})."
                           if ratio_lo <= 1 / 1.15 else
                           f"Predicted {y:.2f} t/ha is just below the lowest yield ever reported here ({rng_txt}).")
            else:
                env_msg = f"Predicted {y:.2f} t/ha is inside the past range for this crop-state-season ({lo:.2f}-{hi:.2f} t/ha)."
            items.append(Evidence(
                "historical_envelope", "consistency", s_env, sev, env_msg,
                value=round(y, 3), expected=f"{lo:.2f}-{hi:.2f} t/ha", source="data.gov.in crop statistics"))

            # 4. year-on-year change vs. the most recent observation
            last_year, last_y = float(series[-1, 0]), float(series[-1, 1])
            if case["year"] - last_year <= 3:
                yoy_item, yoy_flags = self.yoy_evidence(y, last_y, int(last_year))
                items.append(yoy_item); flags += yoy_flags

        rep = self.finish(self.name, items, confidence, flags)
        rep.extras.update({"anomaly_score_abs_z": abs(z), "expected_yield_t_ha": expected,
                           "history_years": n, "reference": label,
                           "trend_log_expected": exp_log, "trend_sigma": sigma, "weather_effect_pct": 0.0,
                           "district_expected_t_ha": dref[0] if dref else None, "district_n": dref[1] if dref else 0,
                           "district_coverage": dref[2] if dref else 0.0,
                           "score_without_reconciliation": rep.score,
                           "warning_without_reconciliation": any(e.severity == WARNING for e in items)})
        if series is not None and case["year"] - float(series[-1, 0]) <= 3:
            rep.extras["last_yield_t_ha"], rep.extras["last_year"] = float(series[-1, 1]), int(series[-1, 0])
        if series is not None:
            rep.extras.update({"history_min_t_ha": float(series[:, 1].min()), "history_max_t_ha": float(series[:, 1].max()),
                               "history_first_year": int(series[0, 0]), "history_last_year": int(series[-1, 0])})
        return rep

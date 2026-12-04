"""PRAMANA end-to-end: candidate prediction -> independent agents -> verification engine.

    pr = Pramana().fit(data)                    # data = integrated dataset with a 'split' column
    table = pr.agent_table(test_df)              # one row per case: agent scores, flags, uncertainty
    decisions = pr.engine.score_table(table)     # ACS + ACCEPT / REVIEW / FLAG
    result = pr.verify_case({...})               # full evidence trail for one case (API / dashboard)
"""
from __future__ import annotations

import math

import joblib
import numpy as np
import pandas as pd

from pramana.agents import (CropRequirementAgent, HistoricalEvidenceAgent, SoilAgent, WeatherAgent,
                            YieldPredictionAgent)
from pramana.agents.base import CRITICAL, WARNING, is_missing
from pramana.data.district import load_district
from pramana.data.integrate import season_window
from pramana.engine import AGENTS, EngineSettings, VerificationEngine
from pramana.engine.v2 import RISK_INPUTS
from pramana.models.yield_model import make_yield_model

UNITS = {"yield": "t/ha", "rainfall": "mm", "rain_dep_pct": "% of 1961-2010 normal", "temperature": "deg C",
         "rh": "%", "srad": "MJ/m2/day", "gwr": "0-1 (root-zone wetness)", "soil_ph": "pH (water)", "soil_oc_pct": "%",
         "soil_n_g_kg": "g/kg total N", "avail_NPK": "kg/ha (soil test)", "risk": "probability 0-1"}

CASE_FIELDS = ["crop", "state", "season", "window", "year", "rain_season_mm", "rain_annual_mm", "rain_normal_mm",
               "rain_normal_sd", "rain_dep_pct", "t2m", "tmax", "tmin_winter", "rh", "srad", "gwr", "nasa_prec_season",
               "t2m_annual", "soil_ph", "soil_oc_pct", "soil_n_g_kg", "soil_clay_pct", "soil_sand_pct", "soil_cec",
               "pesticides_national_t", "lag1_log", "mean3_log", "n_prev", "district_log", "lag1_log_missing",
               "mean3_log_missing", "district_log_missing", "trend_log", "sd_log", "rain_annual_partial"]


class Pramana:
    def __init__(self, feature_set: str = "enhanced", engine_settings: EngineSettings | None = None, model_params=None,
                 v2_agents: bool | None = None):
        self.feature_set = feature_set
        # v2 agent behaviour (established-cultivation demotion of the ECOCROP temperature veto); on by default
        # with the v2 predictor, off for the v1 configuration so v1 results stay reproducible
        self.v2_agents = (feature_set in ("residual", "history_residual")) if v2_agents is None else v2_agents
        self.model_params = model_params or {}
        self.engine = VerificationEngine(engine_settings)

    # ------------------------------------------------------------------ training
    def fit(self, data: pd.DataFrame, district: pd.DataFrame | None = None, pool_years: int = 5) -> "Pramana":
        train = data[data["split"] == "train"]
        val = data[data["split"] == "validation"]
        history = data[data["split"].isin(["train", "validation"])]   # never the test years
        self.model = make_yield_model(self.feature_set, self.model_params).fit(train)
        if self.feature_set == "history_residual":
            self.yield_agent = YieldPredictionAgent(self.model).calibrate_normalized(
                self.residual_pool(history, pool_years))
        else:
            self.yield_agent = YieldPredictionAgent(self.model).calibrate(val)
        self.agents = {
            "historical": HistoricalEvidenceAgent().fit(history, district=load_district() if district is None else district),
            "crop_requirement": CropRequirementAgent().fit(train),
            "weather": WeatherAgent().fit(train),
            "soil": SoilAgent().fit(train),
        }
        self.agents["crop_requirement"].demote_when_established = getattr(self, "v2_agents", False)
        # v2.2: heat thresholds are advisory (monthly-extreme Tmax vs daily literature thresholds)
        self.agents["crop_requirement"].heat_advisory_only = self.feature_set == "history_residual"
        self.reference_ = data.copy()     # for filling missing inputs in the API
        return self

    def residual_pool(self, history: pd.DataFrame, n_years: int = 5) -> pd.DataFrame:
        """v2.2: genuine forecast errors of the last n_years known years; year t is predicted by a model trained on
        years <= t-3 (the same lead as the deployed model)."""
        from pramana.models.forecasters import refill_history
        rows = []
        for t in sorted(history["year"].unique())[-n_years:]:
            sub = history[history["year"] <= t]
            sub = refill_history(sub, sub["year"] <= t - 3)
            tr = sub[sub["year"] <= t - 3]
            if tr.empty:
                continue
            m = make_yield_model(self.feature_set, self.model_params).fit(tr)
            te = sub[sub["year"] == t]
            rows.append(pd.DataFrame({"year": t, "yield_t_ha": te["yield_t_ha"].to_numpy(), "pred": m.predict(te),
                                      "sigma": m.sigma(te)}))
        return pd.concat(rows, ignore_index=True)

    # ------------------------------------------------------------------ batch
    def candidates(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.yield_agent.predict_cases(df, with_cf=True)

    @staticmethod
    def _case(row: pd.Series, cand: pd.Series) -> dict:
        case = {k: (row[k] if k in row.index else None) for k in CASE_FIELDS}
        for k in ("soil_source", "avail_N_kg_ha", "avail_P_kg_ha", "avail_K_kg_ha"):
            if k in row.index:
                case[k] = row[k]
        case.update({k: float(cand[k]) for k in ["y_pred", "y_model", "y_lo", "y_hi", "rel_width", "ood", "y_cf_normal",
                                                 "interval_calibrated"] if k in cand.index})
        return case

    # stress needed before the Weather agent's evidence may shift the historical expectation
    RECONCILE_MIN_STRESS = 0.25          # same level at which the Weather agent's response check starts
    RECONCILE_LIMITS = (-0.7, 0.4)       # weather effect is capped at -50% / +49% (log scale)
    reconcile_strength = 1.0             # share of the model's weather effect applied (chosen on validation years)

    def run_agents(self, case: dict, active=None) -> dict:
        import time
        reports, self._last_timings_ms = {}, {}
        for a, ag in self.agents.items():
            if active is None or a in active:
                t0 = time.perf_counter()
                reports[a] = ag.check(case)
                self._last_timings_ms[a] = round(1000 * (time.perf_counter() - t0), 2)
        if getattr(self, "reconcile", True):
            self._reconcile(reports, case)
        return reports

    def _reconcile(self, reports: dict, case: dict) -> None:
        """Weather explains history: if the Weather agent shows a stressful season (and its own data
        are plausible), the Historical agent judges the candidate against a trend shifted by the
        model's estimate of the weather effect, log(y_model / y_under_normal_weather)."""
        h, w = reports.get("historical"), reports.get("weather")
        if h is None or w is None or h.abstained or w.abstained:
            return
        if any(e.severity == CRITICAL for e in w.evidence) or w.extras.get("stress_index", 0) < self.RECONCILE_MIN_STRESS:
            return
        y, ym, ycf = case.get("y_pred"), case.get("y_model"), case.get("y_cf_normal")
        if any(is_missing(v) or v <= 0 for v in (y, ym, ycf)):
            return
        effect = getattr(self, "reconcile_strength", 1.0) * float(np.clip(math.log(ym / ycf), *self.RECONCILE_LIMITS))
        if effect > -0.03 or getattr(self, "reconcile_strength", 1.0) <= 0:               # the model sees no weather loss: nothing to explain
            return
        why = w.extras.get("stress_reasons") or "this season's weather"
        reports["historical"] = self.agents["historical"].apply_weather_effect(h, y, effect, why)

    def evidence_row(self, case: dict, reps: dict) -> dict:
        """One agent-table row (agent scores, flags, raw evidence) - shared by agent_table and verify_case."""
        row = VerificationEngine.table_row(reps, self.yield_agent.u_model(case["rel_width"]), case["ood"])
        row["flags"] = ";".join(sorted({f for r in reps.values() for f in r.flags}))
        row["n_critical"] = sum(e.severity == CRITICAL for r in reps.values() for e in r.evidence)
        row["n_warning"] = sum(e.severity == WARNING for r in reps.values() for e in r.evidence)
        hx = reps["historical"].extras if "historical" in reps else {}
        row["hist_abs_z"] = hx.get("anomaly_score_abs_z", np.nan)
        row["hist_expected"] = hx.get("expected_yield_t_ha", np.nan)
        row["weather_effect_pct"] = hx.get("weather_effect_pct", 0.0)
        row["weather_stress"] = reps["weather"].extras.get("stress_index", np.nan) if "weather" in reps else np.nan
        for c in RISK_INPUTS:                    # raw evidence for the v2 risk model (engine/v2.py)
            v = case.get(c)
            row[f"in_{c}"] = v if isinstance(v, str) else (np.nan if is_missing(v) else float(v))
        row["s_historical_raw"] = row["s_historical"] if row["c_historical"] == 0 else hx.get("score_without_reconciliation", row["s_historical"])
        row["warn_historical_raw"] = bool(hx.get("warning_without_reconciliation", row["warn_historical"]))
        for k in ("y_pred", "y_lo", "y_hi", "rel_width", "y_cf_normal"):
            row[k] = case.get(k)
        row["interval_calibrated"] = float(case.get("interval_calibrated", 1.0))
        return row

    def agent_table(self, df: pd.DataFrame, cand: pd.DataFrame | None = None, keep_reports: bool = False):
        """Per-case agent results. `cand` may override y_pred (e.g. a corrupted candidate)."""
        cand = self.candidates(df) if cand is None else cand
        rows, reports = [], []
        for idx in df.index:
            case = self._case(df.loc[idx], cand.loc[idx])
            reps = self.run_agents(case)
            row = self.evidence_row(case, reps)
            rows.append(row)
            if keep_reports:
                reports.append(reps)
        t = pd.DataFrame(rows, index=df.index).drop(columns=["y_pred", "y_lo", "y_hi", "rel_width", "y_cf_normal"])
        t = pd.concat([t, cand[["y_pred", "y_lo", "y_hi", "rel_width", "y_cf_normal"]]], axis=1)
        if "y_model" in cand:
            t["y_model"] = cand["y_model"].to_numpy()
        return (t, reports) if keep_reports else t

    # ------------------------------------------------------------------ single case
    WEATHER_FIELDS = ["rain_season_mm", "rain_annual_mm", "rain_normal_mm", "rain_normal_sd", "rain_dep_pct", "t2m", "tmax",
                      "tmin_winter", "rh", "srad", "gwr", "nasa_prec_season", "t2m_annual", "rain_annual_partial"]
    HISTORY_FIELDS = ["lag1_log", "mean3_log", "n_prev", "district_log", "lag1_log_missing", "mean3_log_missing",
                      "district_log_missing", "trend_log", "sd_log"]

    def complete_case(self, inp: dict) -> dict:
        if getattr(self, "feature_set", "") == "history_residual":
            return self._complete_case_v22(inp)
        return self._complete_case_v1(inp)

    def _complete_case_v22(self, inp: dict) -> dict:
        """v2.2: never fill an input with an average of other years. Sources, in order:
        user value -> the official record itself -> the same state's observed rainfall for that season and year ->
        history computed from earlier official yields -> MISSING. ``case['input_provenance']`` records each source."""
        ref = self.reference_
        case = dict(inp)
        case["window"] = season_window(case["crop"], case["season"])
        prov = {k: "user supplied" for k, v in inp.items() if v not in (None, "") and k in CASE_FIELDS}
        m = ref[(ref.state == case["state"]) & (ref.crop == case["crop"]) & (ref.season == case["season"]) & (ref.year == case["year"])]
        if not m.empty:
            r = m.iloc[0]
            for k in CASE_FIELDS:
                if case.get(k) in (None, "") and k in r.index and not is_missing(r[k]):
                    case[k] = r[k] if isinstance(r[k], str) else float(r[k])
                    prov.setdefault(k, "official record (dataset)" if k not in self.WEATHER_FIELDS else "observed (IMD, dataset record)")
        else:
            w = ref[(ref.state == case["state"]) & (ref.window == case["window"]) & (ref.year == case["year"])]
            for k in ["rain_season_mm", "rain_annual_mm", "rain_normal_mm", "rain_normal_sd", "rain_dep_pct", "rain_annual_partial"]:
                if case.get(k) in (None, "") and not w.empty and k in w and w[k].notna().any():
                    case[k] = float(w[k].dropna().iloc[0])
                    prov.setdefault(k, "observed (IMD, same state and season, that year)")
            h = ref[(ref.state == case["state"]) & (ref.crop == case["crop"]) & (ref.season == case["season"])
                    & (ref.year < case["year"])].sort_values("year")
            ly, yrs = np.log(h["yield_t_ha"].to_numpy(float)), h["year"].to_numpy()
            near = yrs >= case["year"] - 5
            if case.get("lag1_log") in (None, ""):
                ok = len(yrs) and yrs[-1] >= case["year"] - 3
                case["lag1_log"], case["lag1_log_missing"] = (float(ly[-1]), 0.0) if ok else (np.nan, 1.0)
                case["n_prev"] = float(near.sum())
                if near.sum():
                    case["mean3_log"], case["mean3_log_missing"] = float(ly[near][-3:].mean()), 0.0
                else:
                    case["mean3_log"], case["mean3_log_missing"] = np.nan, 1.0
                case["sd_log"] = float(np.std(ly[-5:], ddof=1)) if len(ly) >= 3 else np.nan
                case["district_log"], case["district_log_missing"] = case["mean3_log"], 1.0
                case["trend_log"] = case["mean3_log"]
                if case["lag1_log_missing"] == 1:
                    case["lag1_log"] = case["mean3_log"]
                for k in self.HISTORY_FIELDS:
                    prov.setdefault(k, "computed from earlier official yields" if near.sum() else "missing (no earlier official yield)")
        if any(is_missing(case.get(k)) for k in ("mean3_log",)):
            # no history at all: the model falls back to the crop's training mean; flagged as missing evidence
            tr = ref[(ref["split"] == "train") & (ref["crop"] == case["crop"])]
            fb = float(np.log(tr["yield_t_ha"]).mean()) if len(tr) else 0.0
            for k in ("lag1_log", "mean3_log", "district_log", "trend_log"):
                if is_missing(case.get(k)):
                    case[k] = fb
            case.update({"lag1_log_missing": 1.0, "mean3_log_missing": 1.0, "district_log_missing": 1.0,
                         "n_prev": float(case.get("n_prev") or 0)})
            prov["history"] = "missing: crop average used as a placeholder (not evidence)"
        for k in CASE_FIELDS:
            if k not in case or is_missing(case.get(k)):
                if k not in ("crop", "state", "season", "window"):
                    case[k] = np.nan
                prov.setdefault(k, "missing")
        if case.get("rain_normal_mm") and not is_missing(case.get("rain_season_mm")) and "rain_dep_pct" not in inp:
            case["rain_dep_pct"] = 100.0 * (case["rain_season_mm"] / case["rain_normal_mm"] - 1.0)
        case["input_provenance"] = prov
        return case

    def _complete_case_v1(self, inp: dict) -> dict:
        """Fill missing inputs from the reference dataset (same state/crop/season/year if known,
        otherwise same state + season window + year, otherwise state averages)."""
        ref = self.reference_
        case = dict(inp)
        case["window"] = season_window(case["crop"], case["season"])
        m = ref[(ref.state == case["state"]) & (ref.crop == case["crop"]) & (ref.season == case["season"]) & (ref.year == case["year"])]
        if m.empty:
            m = ref[(ref.state == case["state"]) & (ref.window == case["window"]) & (ref.year == case["year"])]
        if m.empty:
            m = ref[(ref.state == case["state"]) & (ref.window == case["window"])]
        if m.empty:
            m = ref[ref.state == case["state"]]
        if not m.empty:
            base = m.select_dtypes("number").mean()
            for k in CASE_FIELDS:
                if k in base.index and (case.get(k) is None or (isinstance(case.get(k), float) and math.isnan(case[k]))):
                    case[k] = float(base[k])
        if case.get("rain_normal_mm") and case.get("rain_season_mm") is not None:
            case["rain_dep_pct"] = 100.0 * (case["rain_season_mm"] / case["rain_normal_mm"] - 1.0)
        return case

    # input groups for "what moved the number" (one group at a time set to its usual value)
    EXPLAIN_GROUPS = {
        "weather": ["rain_season_mm", "rain_annual_mm", "rain_dep_pct", "t2m", "tmax", "tmin_winter", "rh", "srad", "gwr"],
        "recent_yields": ["lag1_log", "mean3_log", "n_prev", "lag1_log_missing", "mean3_log_missing"],
        "district_expectation": ["district_log", "district_log_missing"],
        "soil": ["soil_ph", "soil_oc_pct", "soil_n_g_kg", "soil_clay_pct", "soil_sand_pct", "soil_cec"],
        "year_trend": ["year"],
    }

    def explain_prediction(self, case: dict) -> list[dict]:
        """For each input group: the model's prediction with that group set to its usual value for this crop,
        state and season (training years), and the difference. Approximate and one group at a time; it shows
        which inputs moved this prediction away from a typical year, not an exact decomposition."""
        cols = set(self.model.columns_)
        frame = pd.DataFrame([case])
        base = float(self.model.predict(frame)[0])
        ref = self.reference_
        tr = ref[(ref["split"] == "train") & (ref["crop"] == case["crop"])]
        local = tr[(tr["state"] == case["state"]) & (tr["season"] == case["season"])]
        pool = local if len(local) >= 3 else tr
        out = []
        for group, members in self.EXPLAIN_GROUPS.items():
            members = [m for m in members if m in cols and m in pool]
            if not members:
                continue
            f = frame.copy()
            if group == "weather":
                usual = float(self.model.counterfactual_normal_weather(frame)[0])
            else:
                for m in members:
                    f[m] = float(pool[m].median()) if m != "year" else float(np.median(tr["year"]))
                usual = float(self.model.predict(f)[0])
            out.append({"group": group, "prediction_t_ha": base, "with_usual_values_t_ha": usual,
                        "effect_t_ha": base - usual, "reference": "same crop-state-season, training years"
                        if pool is local else "same crop, training years"})
        return sorted(out, key=lambda r: -abs(r["effect_t_ha"]))

    def verify_case(self, inp: dict) -> dict:
        import time
        t_start = time.perf_counter()
        case = self.complete_case(inp)
        frame = pd.DataFrame([case])
        t0 = time.perf_counter()
        cand = self.candidates(frame).iloc[0]
        t_model = round(1000 * (time.perf_counter() - t0), 2)
        model_pred = float(cand["y_pred"])
        if inp.get("candidate_yield") not in (None, ""):
            case["y_pred"] = float(inp["candidate_yield"])
            case["candidate_is_claim"] = True
            cand = cand.copy(); cand["y_pred"] = case["y_pred"]
        case.update({k: float(cand[k]) for k in ["y_pred", "y_model", "y_lo", "y_hi", "rel_width", "ood", "y_cf_normal",
                                                 "interval_calibrated"] if k in cand.index})
        reports = self.run_agents(case)
        yrep = self.yield_agent.report(case)
        res = self.engine.verify(reports, yrep, self.yield_agent.u_model(case["rel_width"]), case["ood"])
        out = res.to_dict()
        out["case"] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in case.items()}
        out["model_prediction_t_ha"] = round(model_pred, 4)
        out["candidate_yield_t_ha"] = round(case["y_pred"], 4)
        out["candidate_source"] = "user supplied" if inp.get("candidate_yield") not in (None, "") else "PRAMANA yield model"
        if getattr(self, "engine_v23", None) is not None:
            out.update(self._verify_v23(case, reports, out))
        elif getattr(self, "engine_v22", None) is not None:
            out.update(self._verify_v22(case, reports, out))
        elif getattr(self, "engine_v2", None) is not None:
            out.update(self._verify_v2(case, reports, out))
        out["units"] = UNITS
        out["model_version"] = getattr(self, "version", "1.0")
        out["timings_ms"] = {"yield_prediction": t_model, **getattr(self, "_last_timings_ms", {}),
                             "total": round(1000 * (time.perf_counter() - t_start), 2)}
        return out

    def _verify_v23(self, case: dict, reports: dict, v1_out: dict) -> dict:
        """v2.3: model predictions decided by engine/v23.py; claimed values and Part A vetoes exactly as in v2.2."""
        out = self._verify_v22(case, reports, v1_out)
        row = pd.DataFrame([self.evidence_row(case, reports)])
        row["y_model"] = case.get("y_model")
        row["candidate_is_claim"] = bool(case.get("candidate_is_claim", False))
        sc = self.engine_v23.score_table(row).iloc[0]
        if bool(sc["is_claim"]):
            out["decision_engine"] = out["decision_engine"].replace("PRAMANA v2.2", "PRAMANA v2.3 (claim check unchanged from v2.2)")
            if out["v2"].get("is_claim") is False:       # submitted value equal to the prediction (release fix)
                head = {"ACCEPT": "ACCEPT - consistent with the evidence and a low estimated chance of a large error.",
                        "REVIEW": "REVIEW - ambiguous, or not enough evidence to decide; a person should check it before use.",
                        "FLAG": "FLAG - the evidence contradicts this value or a large error is likely; do not use without correction."}
                out["decision"] = str(sc["decision"])
                out["explanation"] = (head[out["decision"]] + " Reason: " + str(sc["decision_reason"]) +
                                      ". The submitted value equals the model prediction (0 interval half-widths away).")
                out["v2"].update({"decision": str(sc["decision"]), "decision_reason": str(sc["decision_reason"]), "is_claim": True})
            out["v2"].update({"engine_version": "2.3", "risk_is_calibrated_probability": False,
                              "risk_type": "claim plausibility score (not a calibrated probability)",
                              "risk_definition": "Plausibility score for a submitted value: the error-risk model was trained "
                                                 "on model-prediction errors, so this is not a calibrated probability that "
                                                 "the submitted value is wrong"})
            return out
        s = self.engine_v23.s
        dec, risk = str(sc["decision"]), float(sc["risk"])
        calibrated = bool(sc["risk_is_calibrated_probability"])
        head = {"ACCEPT": "ACCEPT - consistent with the evidence and a low estimated chance of a large error.",
                "REVIEW": "REVIEW - ambiguous, or not enough evidence to decide; a person should check it before use.",
                "FLAG": "FLAG - the evidence contradicts this value or a large error is likely; do not use without correction."}[dec]
        out["decision"] = dec
        out["explanation"] = head + " Reason: " + str(sc["decision_reason"]) + "."
        out["decision_engine"] = ("PRAMANA v2.3 (Part A agronomic vetoes + weather-independent, Platt-calibrated error-risk "
                                  "model + risk-coverage thresholds; claimed values checked as in v2.2)")
        out["v2"].update({
            "decision": dec, "decision_reason": str(sc["decision_reason"]), "risk_of_large_error": round(risk, 4),
            "risk_is_calibrated_probability": calibrated, "risk_type": str(sc["risk_type"]),
            "evidence_pattern": str(sc["evidence_pattern"]),
            "risk_definition": ("Estimated chance that this prediction is more than 30% away from the official yield "
                                "(logistic model on history and interval evidence, no weather input; Platt-calibrated on "
                                "2014-2017 out-of-fold cases)" if calibrated else
                                "Risk score: this evidence pattern had too few development cases to calibrate a probability"),
            "tau_accept": round(s.tau_accept, 4), "tau_flag": round(s.tau_flag, 4),
            "sufficient_evidence": bool(sc["sufficient_evidence"]), "part_a_veto": bool(sc["veto"]),
            "risk_v22": round(float(sc["risk_v22"]), 4), "engine_version": "2.3"})
        return out

    def _verify_v22(self, case: dict, reports: dict, v1_out: dict) -> dict:
        """v2.2 decision for one case (engine/v22.py). Output keeps the v2.1 'v2' block for the web app."""
        row = pd.DataFrame([self.evidence_row(case, reports)])
        row["y_model"] = case.get("y_model")
        sc = self.engine_v22.score_table(row).iloc[0]
        s = self.engine_v22.s
        prov = case.get("input_provenance", {})
        missing = []
        for a, r in reports.items():
            if r.abstained:
                missing.append(f"{a.replace('_', ' ').title()} agent had no usable evidence (abstained).")
        if is_missing(case.get("rain_dep_pct")):
            missing.append("IMD rainfall for this season and year is not available (missing - not assumed normal).")
        if case.get("lag1_log_missing") == 1 or case.get("mean3_log_missing") == 1:
            missing.append("No official yield for this crop, state and season in recent years: history evidence is weak or absent.")
        if not bool(case.get("interval_calibrated", 1.0)):
            missing.append("The prediction range is not a calibrated 80% interval (fewer than 3 earlier official records).")
        missing.append("NASA POWER weather and SoilGrids soil are not used in v2.2 (provenance could not be verified).")
        if case.get("soil_source") == "field_test":
            missing.append("A soil test was supplied: the Soil agent uses it as user-reported evidence.")
        dec, risk, z = str(sc["decision"]), float(sc["risk"]), float(sc["candidate_z"])
        head = {"ACCEPT": "ACCEPT - consistent with the evidence and a low estimated chance of a large error.",
                "REVIEW": "REVIEW - ambiguous, or not enough evidence to decide; a person should check it before use.",
                "FLAG": "FLAG - the evidence contradicts this value or a large error is likely; do not use without correction."}[dec]
        expl = head + " Reason: " + str(sc["decision_reason"]) + "."
        if bool(sc["is_claim"]):
            expl += (f" The value is {z:.2f} interval half-widths from the model prediction "
                     f"({'inside' if z <= 1 else 'outside'} the 80% interval; FLAG beyond {s.z_flag:.2f}).")
        return {"decision": dec, "explanation": expl,
                "decision_engine": "PRAMANA v2.2 (Part A agronomic vetoes + calibrated three-class error-risk model + "
                                   "interval check for claimed values; abstains when local history is missing)",
                "v1": {"decision": v1_out["decision"], "agronomic_consistency_score": v1_out["agronomic_consistency_score"],
                       "explanation": v1_out["explanation"]},
                "v2": {"decision": dec, "decision_reason": str(sc["decision_reason"]), "risk_of_large_error": round(risk, 4),
                       "risk_definition": "Estimated chance that this value is more than 30% away from the official "
                                          "yield (three-class logistic model on all rolling-origin cases 2004-2017; "
                                          "calibrated, not a guarantee)",
                       "tau_accept": round(s.tau_accept, 4), "tau_flag": round(s.tau_flag, 4), "part_a_veto": bool(sc["veto"]),
                       "sufficient_evidence": bool(sc["sufficient_evidence"]), "claim_gate": bool(s.claim_gate),
                       "is_claim": bool(sc["is_claim"]), "candidate_z": round(z, 3), "z_flag": round(s.z_flag, 3)},
                "input_provenance": prov,
                "missing_evidence": missing}

    def _verify_v2(self, case: dict, reports: dict, v1_out: dict) -> dict:
        """v2.1 two-part decision for one case; the v1 result is kept under 'v1' for comparison."""
        row = pd.DataFrame([self.evidence_row(case, reports)])
        sc = self.engine_v2.score_table(row).iloc[0]
        s = self.engine_v2.s
        missing = []
        for a, r in reports.items():
            if r.abstained:
                missing.append(f"{a.replace('_', ' ').title()} agent had no usable evidence (abstained).")
        if all(is_missing(case.get(k)) for k in ("t2m", "tmax", "rh", "srad", "gwr")):
            missing.append("NASA POWER temperature, humidity, radiation and soil-wetness inputs are missing.")
        if case.get("lag1_log_missing") == 1:
            missing.append("No official yield for this crop, state and season in the last 3 years.")
        if case.get("ood", 0) >= 1.0:
            missing.append("This crop-state-season was never seen when the model was trained.")
        if case.get("soil_source") != "field_test":
            missing.append("Soil values are state averages of modelled SoilGrids maps (provenance unverified), not a soil test.")
        dec, risk = str(sc["decision"]), float(sc["risk"])
        head = {"ACCEPT": "ACCEPT - low estimated risk of a large error and enough independent evidence.",
                "REVIEW": "REVIEW - the case is ambiguous or lacks evidence; a person should check it before use.",
                "FLAG": "FLAG - the candidate contradicts the agronomic evidence or has a high estimated error risk."}[dec]
        why = {"agronomic contradiction (Part A veto)": "Critical finding: " + (v1_out["vetoes"][0] if v1_out["vetoes"] else "agronomic contradiction."),
               "high estimated error risk": f"Estimated risk of a >30% error {100 * risk:.0f}% (flag at {100 * s.tau_flag:.0f}%).",
               "low estimated error risk, sufficient evidence": f"Estimated risk of a >30% error {100 * risk:.0f}% (accept at or below {100 * s.tau_accept:.0f}%).",
               "historical evidence warns (claim gate)": "The Historical Evidence agent warns about this value, so it is not accepted without a check.",
               "insufficient evidence": "Not enough independent evidence to accept: " + (missing[0] if missing else "history missing."),
               "intermediate risk": f"Estimated risk of a >30% error {100 * risk:.0f}% is between the accept ({100 * s.tau_accept:.0f}%) and flag ({100 * s.tau_flag:.0f}%) limits."}
        expl = head + " " + why.get(str(sc["decision_reason"]), "")
        return {"decision": dec, "explanation": expl,
                "decision_engine": "PRAMANA v2.1 two-part engine (Part A agronomic vetoes + Part B calibrated error-risk model)",
                "v1": {"decision": v1_out["decision"], "agronomic_consistency_score": v1_out["agronomic_consistency_score"],
                       "explanation": v1_out["explanation"]},
                "v2": {"decision": dec, "decision_reason": str(sc["decision_reason"]), "risk_of_large_error": round(risk, 4),
                       "risk_definition": "estimated probability that the candidate is more than 30% from the official yield "
                                          "(logistic model calibrated on rolling-origin cases 2004-2011)",
                       "tau_accept": round(s.tau_accept, 4), "tau_flag": round(s.tau_flag, 4), "part_a_veto": bool(sc["veto"]),
                       "sufficient_evidence": bool(sc["sufficient_evidence"]), "claim_gate": bool(getattr(s, "claim_gate", False))},
                "missing_evidence": missing}

    # ------------------------------------------------------------------ persistence
    def save(self, path):
        from pramana.serialization import save_model
        save_model(self, path)

    @staticmethod
    def load(path, allow_mismatch=None) -> "Pramana":
        from pramana.serialization import load_model
        return load_model(path, allow_mismatch)

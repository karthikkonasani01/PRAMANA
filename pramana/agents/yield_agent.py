"""Yield Prediction Agent - produces the candidate yield (the base-paper stage) plus the
uncertainty information the verification engine needs.

Outputs per case
  y_pred        candidate yield (t/ha) from the Gradient Boosting model
  y_lo, y_hi    80% prediction interval, calibrated on the validation years with
                conformalized quantile regression (Romano et al., 2019)
  rel_width     (y_hi - y_lo) / y_pred  -> model uncertainty
  ood           0..1 percentile of how unusual the inputs are vs. training (1 = never seen)
  y_cf_normal   prediction for the same case under normal weather (for the Weather Agent)
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from pramana.agents.base import INFO, OK, WARNING, AgentReport, Evidence, ramp_up
from pramana.models.yield_model import YieldModel


class YieldPredictionAgent:
    name = "yield_prediction"

    def __init__(self, model: YieldModel, coverage: float = 0.8):
        self.model = model
        self.coverage = coverage
        self.q_ = 0.0
        self.width_ref_ = (0.3, 1.0)

    def calibrate(self, val: pd.DataFrame) -> "YieldPredictionAgent":
        lo, hi = self.model.predict_interval(val)
        y = val["yield_t_ha"].to_numpy()
        scores = np.maximum(np.log(lo) - np.log(y), np.log(y) - np.log(hi))
        n = len(scores)
        level = min(1.0, math.ceil((n + 1) * self.coverage) / n)
        self.q_ = float(np.quantile(scores, level))
        out = self.predict_cases(val, with_cf=False)
        self.width_ref_ = (float(np.quantile(out["rel_width"], 0.5)), float(np.quantile(out["rel_width"], 0.95)))
        self.val_coverage_raw_ = float(np.mean((y >= lo) & (y <= hi)))
        self.val_coverage_cal_ = float(np.mean((y >= out["y_lo"]) & (y <= out["y_hi"])))
        return self

    # ------------------------------------------------------------------ v2.2: normalised conformal (variant N5)
    MIN_RECORDS_CALIBRATED = 3

    def calibrate_normalized(self, pool: pd.DataFrame) -> "YieldPredictionAgent":
        """pool: out-of-sample cases of earlier years with columns yield_t_ha, pred, sigma (each predicted by a model
        trained >= 3 years before). q = conformal (1-alpha) quantile of |log(y / pred)| / sigma."""
        sc = np.abs(np.log(pool["yield_t_ha"].to_numpy() / pool["pred"].to_numpy())) / pool["sigma"].to_numpy()
        n = len(sc)
        self.mode_ = "normalized"
        self.q_ = float(np.quantile(sc, min(1.0, math.ceil((n + 1) * self.coverage) / n), method="higher"))
        self.pool_years_ = sorted(int(v) for v in pool["year"].unique())
        self.pool_n_ = n
        rw = 2 * np.sinh(self.q_ * pool["sigma"].to_numpy())        # (hi - lo) / pred
        self.width_ref_ = (float(np.quantile(rw, 0.5)), float(np.quantile(rw, 0.95)))
        self.val_coverage_cal_ = float(np.mean(sc <= self.q_))
        return self

    def predict_cases(self, df: pd.DataFrame, with_cf: bool = True) -> pd.DataFrame:
        y = self.model.predict(df)
        if getattr(self, "mode_", "cqr") == "normalized":
            s = self.model.sigma(df)
            lo, hi = y * np.exp(-self.q_ * s), y * np.exp(self.q_ * s)
            calibrated = ((df["n_prev"].fillna(0).to_numpy() >= self.MIN_RECORDS_CALIBRATED)
                          & (df["mean3_log_missing"].fillna(1).to_numpy() == 0))
        else:
            lo, hi = self.model.predict_interval(df)
            lo, hi = lo * math.exp(-self.q_), hi * math.exp(self.q_)
            calibrated = np.ones(len(df), bool)
        lo, hi = np.minimum(lo, y), np.maximum(hi, y)
        out = pd.DataFrame({"y_pred": y, "y_model": y, "y_lo": lo, "y_hi": hi, "rel_width": (hi - lo) / y,
                            "ood": self.model.ood_score(df), "interval_calibrated": calibrated}, index=df.index)
        if with_cf:
            out["y_cf_normal"] = self.model.counterfactual_normal_weather(df)
        return out

    # uncertainty components used by the engine (0 = none, 1 = maximal)
    def u_model(self, rel_width: float) -> float:
        lo, hi = self.width_ref_
        return ramp_up(rel_width, lo, hi)

    @staticmethod
    def u_ood(ood: float, start: float = 0.90, full: float = 0.99) -> float:
        return ramp_up(ood, start, full)

    def report(self, case: dict) -> AgentReport:
        u_m = self.u_model(case["rel_width"])
        u_o = self.u_ood(case["ood"])
        normalized = getattr(self, "mode_", "cqr") == "normalized"
        calibrated = bool(case.get("interval_calibrated", True))
        if normalized and not calibrated:
            iv = Evidence("prediction_interval", "condition", 0.0, WARNING,
                          f"Estimated range {case['y_lo']:.2f}-{case['y_hi']:.2f} t/ha is NOT a calibrated 80% interval: "
                          f"fewer than {self.MIN_RECORDS_CALIBRATED} earlier official records for this crop, state and "
                          "season (such intervals covered only about 66% in development years).",
                          value=round(case["rel_width"], 3), source="normalised split conformal (not calibrated for this case)")
        else:
            iv = Evidence("prediction_interval", "condition", 1 - u_m, WARNING if u_m > 0.7 else (INFO if u_m > 0.3 else OK),
                          f"80% interval {case['y_lo']:.2f}-{case['y_hi']:.2f} t/ha (width {100*case['rel_width']:.0f}% of the prediction).",
                          value=round(case["rel_width"], 3),
                          source=("normalised split conformal on the previous 5 years' forecast errors" if normalized
                                  else "quantile gradient boosting, conformal calibration"))
        items = [
            iv,
            Evidence("input_familiarity", "condition", 1 - u_o, WARNING if case["ood"] >= 0.99 else (INFO if u_o > 0 else OK),
                     ("This crop-state-season was never seen in training." if case["ood"] >= 1.0 else
                      f"Inputs are more unusual than {100*case['ood']:.0f}% of training cases."),
                     value=round(case["ood"], 3), source="k-nearest-neighbour distance to training data"),
        ]
        rep = AgentReport(self.name, None, 1.0, items, [])
        rep.extras.update({"y_pred": case["y_pred"], "y_lo": case["y_lo"], "y_hi": case["y_hi"],
                           "u_model": u_m, "u_ood": u_o})
        return rep

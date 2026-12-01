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

    def predict_cases(self, df: pd.DataFrame, with_cf: bool = True) -> pd.DataFrame:
        y = self.model.predict(df)
        lo, hi = self.model.predict_interval(df)
        lo, hi = lo * math.exp(-self.q_), hi * math.exp(self.q_)
        lo, hi = np.minimum(lo, y), np.maximum(hi, y)
        out = pd.DataFrame({"y_pred": y, "y_model": y, "y_lo": lo, "y_hi": hi, "rel_width": (hi - lo) / y,
                            "ood": self.model.ood_score(df)}, index=df.index)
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
        items = [
            Evidence("prediction_interval", "condition", 1 - u_m, WARNING if u_m > 0.7 else (INFO if u_m > 0.3 else OK),
                     f"80% interval {case['y_lo']:.2f}-{case['y_hi']:.2f} t/ha (width {100*case['rel_width']:.0f}% of the prediction).",
                     value=round(case["rel_width"], 3), source="quantile gradient boosting, conformal calibration"),
            Evidence("input_familiarity", "condition", 1 - u_o, WARNING if case["ood"] >= 0.99 else (INFO if u_o > 0 else OK),
                     ("This crop-state-season was never seen in training." if case["ood"] >= 1.0 else
                      f"Inputs are more unusual than {100*case['ood']:.0f}% of training cases."),
                     value=round(case["ood"], 3), source="k-nearest-neighbour distance to training data"),
        ]
        rep = AgentReport(self.name, None, 1.0, items, [])
        rep.extras.update({"y_pred": case["y_pred"], "y_lo": case["y_lo"], "y_hi": case["y_hi"],
                           "u_model": u_m, "u_ood": u_o})
        return rep

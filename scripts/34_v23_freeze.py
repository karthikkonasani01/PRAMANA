"""v2.3 - fit the selected verifier (V3) on development cases (<= 2017), attach it to the UNCHANGED v2.2 system and
freeze it before the 2018-2022 regression benchmark is scored (that period is previously seen; see the reports).

* risk model: weather-independent logistic regression (binary APE > 30%, C = 0.1) on all oof_cases 2004-2017
* Platt calibrator + thresholds: forward-chained out-of-fold cases of 2014-2017 (year t predicted by a model fitted
  on years < t) - the same procedure as scripts/31 for an evaluation year of 2018
* tau_flag: 95th percentile of calibrated risk of reliable cases with history (false rejection <= 5%)
* tau_accept: largest value with out-of-fold false acceptance <= 40%
* supported evidence patterns (for labelling the risk as a calibrated probability): >= 100 cases and >= 10 unreliable
* predictor, interval, agents, claim check and Part A vetoes: the frozen v2.2 objects, unchanged
Outputs: models/pramana_v23.joblib (+ .env.json), models/engine_v23.yaml, FREEZE_v23.json
"""
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from pramana.engine.v23 import EngineV23, RiskModelV23, V23Settings, availability_pattern  # noqa: E402
from pramana.serialization import environment, load_model, save_model  # noqa: E402

cand = __import__("31_v23_verifier_candidates")
T = ROOT / "reports" / "tables"
FILES = ["pramana/engine/v23.py", "pramana/engine/v22.py", "pramana/pipeline.py", "pramana/api/app.py",
         "scripts/30_v23_root_cause.py", "scripts/31_v23_verifier_candidates.py", "scripts/32_v23_rain_stress.py",
         "scripts/33_v23_select.py", "scripts/34_v23_freeze.py", "scripts/35_v23_regression_benchmark.py",
         "models/pramana_v22.joblib", "models/engine_v22.yaml", "reports/tables/v22/oof_cases.csv.gz",
         "reports/tables/v23/selection_amended.json"]


def main():
    D = pd.read_csv(T / "v22" / "oof_cases.csv.gz", low_memory=False)
    D["y_model"] = np.sqrt(D["y_lo"] * D["y_hi"])
    assert D["year"].max() == 2017
    inner = []
    for t in range(2014, 2018):
        m_t = RiskModelV23("logistic", "binary", 0.1).fit(D[D.year < t], D[D.year < t]["ape"])
        x = D[D.year == t].copy()
        x["raw"] = m_t.raw_risk(x)
        inner.append(x)
    I = pd.concat(inner, ignore_index=True)
    risk = RiskModelV23("logistic", "binary", 0.1).fit(D, D["ape"])
    risk.calibrator_ = LogisticRegression(C=1e6).fit(cand.logit(I["raw"].to_numpy())[:, None], (I["ape"] > 0.3).astype(int))
    ri = risk.calibrator_.predict_proba(cand.logit(I["raw"].to_numpy())[:, None])[:, 1]
    ta, tf = cand.thresholds(ri, I)
    cnt = pd.DataFrame({"p": availability_pattern(I), "y": I["ape"] > 0.3}).groupby("p")["y"].agg(["size", "sum"])
    supported = cnt[(cnt["size"] >= cand.MIN_PATTERN_N) & (cnt["sum"] >= cand.MIN_PATTERN_POS)].index.tolist()
    settings = V23Settings(tau_accept=ta, tau_flag=tf, supported_patterns=supported)

    pr = load_model(ROOT / "models" / "pramana_v22.joblib")
    before = pr.candidates(pd.read_csv(ROOT / "data/processed/panel_v22_dev_1997_2017.csv.gz").query("year >= 2012"))
    pr.engine_v23 = EngineV23(risk, settings, pr.engine_v22)
    pr.version = "2.3"
    save_model(pr, ROOT / "models" / "pramana_v23.joblib")
    pr2 = load_model(ROOT / "models" / "pramana_v23.joblib")
    after = pr2.candidates(pd.read_csv(ROOT / "data/processed/panel_v22_dev_1997_2017.csv.gz").query("year >= 2012"))
    same = float(np.max(np.abs(before[["y_pred", "y_lo", "y_hi"]].to_numpy() - after[["y_pred", "y_lo", "y_hi"]].to_numpy())))
    assert same == 0.0, same
    cfg = {"engine": "v2.3", "selected_estimator": "V3 weather-independent logistic regression (binary APE > 30%, C = 0.1)",
           "features": risk.columns_ + ["crop one-hot"], "tau_accept": ta, "tau_flag": tf,
           "target_false_acceptance": 0.40, "false_rejection_target": 0.05, "calibration": "Platt on forward-chained OOF 2014-2017",
           "calibration_cases": int(len(I)), "calibration_unreliable": int((I["ape"] > 0.3).sum()),
           "supported_patterns": supported, "pattern_counts": {k: [int(a), int(b)] for k, (a, b) in cnt.iterrows()},
           "platt": {"a": float(risk.calibrator_.coef_[0, 0]), "b": float(risk.calibrator_.intercept_[0])},
           "coefficients": risk.coefficients(), "claims_and_vetoes": "frozen v2.2 engine (models/engine_v22.yaml)",
           "predictor_unchanged_max_abs_diff": same}
    (ROOT / "models" / "engine_v23.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    fz = {"frozen_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
          "statement": "v2.3 verifier selected on development data (<= 2017) and frozen before scoring the 2018-2022 "
                       "regression benchmark. 2018-2022 is NOT untouched: it was the v2.2 final test and its v2.2 "
                       "results were inspected. No genuinely untouched period exists.",
          "environment": environment(),
          "sha256": {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in
                     FILES + ["models/pramana_v23.joblib", "models/pramana_v23.joblib.env.json", "models/engine_v23.yaml"]
                     if (ROOT / f).exists()}}
    (ROOT / "FREEZE_v23.json").write_text(json.dumps(fz, indent=1))
    print(yaml.safe_dump({k: cfg[k] for k in ("tau_accept", "tau_flag", "calibration_cases", "calibration_unreliable",
                                               "supported_patterns", "platt", "predictor_unchanged_max_abs_diff")}))


if __name__ == "__main__":
    main()

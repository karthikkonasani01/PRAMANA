"""v2.2 Task 8 - fit the final v2.2 system on development data (<= 2017) and FREEZE it before any 2018-2022 outcome
is read.

Final system
  data        panel 1997-2017, NASA POWER + SoilGrids excluded (mask_unverified)
  predictor   M6-H (alpha 1000, shrink 1, history-dynamics features), trained 1997-2015
  interval    normalised split conformal (N5): forecast errors of 2013-2017, each year predicted by a model trained
              >= 3 years earlier; cases with < 3 earlier records are marked "not calibrated"
  agents      Historical (official yields <= 2017, updated each test year with the previous year's official records),
              Crop Requirement (heat advisory only), Weather (IMD rainfall only), Soil (user soil tests only)
  risk model  three-class logistic (C = 0.1) on ALL rolling-origin cases 2004-2017; risk = P(APE > 30%)
  thresholds  tau_accept = base rate of APE > 30%; tau_flag = 95th percentile of risk of reliable cases eligible for a
              risk FLAG; z_flag = 95th percentile of the interval position of genuine official yields
  engine      v2.2c: Part A vetoes, abstention without local history, claim interval check + claim risk check

Outputs: models/pramana_v22.joblib (+ .env.json), models/engine_v22.yaml, FREEZE_v22.json
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pramana import config as C  # noqa: E402
from pramana.data.panel import mask_unverified, panel_district  # noqa: E402
from pramana.engine.v22 import EngineV22, RiskModelV22, V22Settings, candidate_position  # noqa: E402
from pramana.models.forecasters import refill_history  # noqa: E402
from pramana.pipeline import Pramana  # noqa: E402
from pramana.serialization import environment, save_model  # noqa: E402

T = C.REPORTS / "tables" / "v22"
FR_TARGET = 0.05
FROZEN_SCRIPTS = ["scripts/20_v22_predictors.py", "scripts/21_v22_intervals.py", "scripts/22_v22_oof_tables.py",
                  "scripts/23_v22_verifiers.py", "scripts/24_v22_sensitivity.py", "scripts/25_v22_freeze.py",
                  "scripts/26_v22_final_test.py", "scripts/12a_extract_external.py"]

PROTOCOL = {
    "final_test_years": [2018, 2019, 2020, 2021, 2022],
    "final_test_data": "India Data Portal APY district records (DES), pinned GitHub copy Suryansh2301/crop-prediction "
                       "@ e72233978f8d825b03ae7a18f0dce2ac74ab9939 (SHA-256 fe10fbf1...), aggregated to state with the "
                       "filters of pramana/data/panel.py; IMD rainfall missing for every 2018-2022 season",
    "allowed_updates_during_test": "before year Y the Historical agent and the history features use official records of "
                                   "years <= Y-1 (published before Y); models, interval quantile, risk model, thresholds "
                                   "and rules stay frozen",
    "labels": "reliable APE <= 15%, borderline 15-30%, unreliable APE > 30% (APE of the candidate vs the official yield)",
    "metrics_prediction": ["MALE", "MAPE_pct", "MdAPE_pct", "MAE_t_ha", "RMSE_t_ha", "R2_pct", "share_APE_gt_30_pct",
                           "paired cluster bootstrap (state-year) of MALE differences: M6-H vs M1, M2, v2.1 M6"],
    "metrics_interval": ["coverage overall / year / crop / history class / calibrated flag", "median relative width"],
    "metrics_verification": ["AUROC (APE>30% vs <=30%) and AUROC (reliable vs unreliable)", "AUPRC", "Brier", "ECE",
                             "accept / review / flag %", "false rejection", "false acceptance",
                             "unreliable among accepted", "FLAG precision / recall / F1",
                             "non-acceptance recall (FLAG or REVIEW, labelled as such)", "MAPE accepted vs all",
                             "genuine official yields accepted / reviewed / flagged",
                             "injected entry errors accepted / reviewed / flagged (typology entry_errors.py, seed 2218)",
                             "no-local-history cases accepted / reviewed / flagged",
                             "bootstrap CI of AUROC differences: v2.2 vs historical-only, conformal-only, v2.1 engine"],
    "comparators": ["M1 persistence", "M2 3-year mean", "v2.1 predictor and engine (models/pramana_v2.joblib, frozen 2026-12-02)",
                    "historical-only", "conformal-only (interval width)", "single logistic (the v2.2 risk model alone)"],
    "rule": "scripts/26_v22_final_test.py is run once; no model, rule, threshold or script may change after reading its output",
}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    panel = mask_unverified(pd.read_csv(C.ROOT / "data" / "processed" / "panel_v22_dev_1997_2017.csv.gz"))
    assert panel["year"].max() == 2017
    d = panel.copy()
    d["split"] = np.where(d["year"] <= 2015, "train", "validation")
    d = refill_history(d, d["split"] == "train")
    pr = Pramana("history_residual").fit(d, district=panel_district(2017))
    pr.version = "2.2"

    cases = pd.read_csv(T / "oof_cases.csv.gz", low_memory=False)
    claims = pd.read_csv(T / "oof_claims.csv.gz", low_memory=False)
    for t in (cases, claims):
        if "y_model" not in t:
            t["y_model"] = np.sqrt(t["y_lo"] * t["y_hi"])
    risk = RiskModelV22(C=0.1, target="three_class").fit(cases, cases["ape"])
    rel = cases["ape"] <= 0.15
    elig = (cases["in_n_prev"].fillna(0) >= 1) & (cases["c_historical"].fillna(0) >= 0.3)
    settings = V22Settings(tau_accept=float((cases["ape"] > 0.3).mean()),
                           tau_flag=float(np.quantile(risk.predict_risk(cases[rel & elig]), 1 - FR_TARGET)),
                           z_flag=float(np.quantile(candidate_position(claims), 1 - FR_TARGET)),
                           abstain_rule="no_history", claim_max_risk=True)
    pr.engine_v22 = EngineV22(risk, settings)
    save_model(pr, C.MODELS_DIR / "pramana_v22.joblib")
    settings.to_yaml(C.MODELS_DIR / "engine_v22.yaml", extra={
        "risk_model": "three-class logistic, C=0.1, all rolling-origin cases 2004-2017",
        "risk_coefficients": risk.coefficients(), "interval_q": pr.yield_agent.q_,
        "interval_pool_years": pr.yield_agent.pool_years_, "predictor": "M6-H " + json.dumps(pr.model.config),
        "train_years": list(pr.model.train_years_)})

    files = sorted({*FROZEN_SCRIPTS, *(str(p.relative_to(ROOT)) for p in (ROOT / "pramana").rglob("*.py")),
                    *(str(p.relative_to(ROOT)) for p in (ROOT / "configs").glob("*.yaml")),
                    "models/pramana_v22.joblib", "models/pramana_v22.joblib.env.json", "models/engine_v22.yaml",
                    "models/pramana_v2.joblib", "models/pramana_v2.joblib.env.json",
                    "data/processed/panel_v22_dev_1997_2017.csv.gz", "data/external/idp_apy_8crops_1997_2017.csv",
                    "requirements-lock.txt"})
    freeze = {"frozen_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
              "statement": "Frozen before any 2018-2022 yield was extracted or read. The 2012-2014 and 2015-2017 "
                           "results were inspected during development and are development data in v2.2.",
              "environment": environment(), "protocol": PROTOCOL,
              "selected": {"predictor": "M6-H", "interval": "N5 normalised split conformal, 80%",
                           "engine": "v2.2c", "thresholds": {k: getattr(settings, k) for k in ("tau_accept", "tau_flag", "z_flag")},
                           "interval_q": pr.yield_agent.q_, "interval_pool_years": pr.yield_agent.pool_years_},
              "sha256": {f: sha(ROOT / f) for f in files if (ROOT / f).exists()}}
    (ROOT / "FREEZE_v22.json").write_text(json.dumps(freeze, indent=1))
    print(json.dumps(freeze["selected"], indent=1), len(freeze["sha256"]), "files hashed")


if __name__ == "__main__":
    main()

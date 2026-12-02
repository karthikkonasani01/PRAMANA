"""v2.2 audit: recompute the headline claims from raw case files and check the protocol (reports/tables/v22_final/audit_checks.csv).
Each check prints PASS / FAIL with the recomputed value; nothing is read from the summary tables except to compare."""
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
T = ROOT / "reports" / "tables"
rows = []


def check(name, ok, value, expected=""):
    rows.append({"check": name, "result": "PASS" if ok else "FAIL", "value": value, "expected": expected})
    print(("PASS " if ok else "FAIL ") + name, "|", value)


# ---- protocol
fz = json.loads((ROOT / "FREEZE_v22.json").read_text())
bad = [f for f, h in fz["sha256"].items() if hashlib.sha256((ROOT / f).read_bytes()).hexdigest() != h]
check("all frozen files unchanged since the freeze", not bad, f"{len(fz['sha256']) - len(bad)}/{len(fz['sha256'])} match")
tag_time = subprocess.run(["git", "log", "-1", "--format=%cI", "v2.2-freeze"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
first_2018 = subprocess.run(["git", "log", "--diff-filter=A", "--format=%cI", "--", "data/external/idp_apy_8crops_2018_2022.csv"],
                            cwd=ROOT, capture_output=True, text=True).stdout.strip().splitlines()
check("2018-2022 extract first committed after the freeze tag", bool(first_2018) and first_2018[-1] > tag_time,
      f"freeze {tag_time}, extract {first_2018[-1] if first_2018 else 'missing'}")
dev = pd.read_csv(ROOT / "data/processed/panel_v22_dev_1997_2017.csv.gz")
check("development panel contains no year after 2017", dev["year"].max() == 2017, int(dev["year"].max()))
leaks = []
for f in ["19_v22_panel.py", "20_v22_predictors.py", "21_v22_intervals.py", "22_v22_oof_tables.py", "23_v22_verifiers.py",
          "24_v22_sensitivity.py", "25_v22_freeze.py"]:
    src = (ROOT / "scripts" / f).read_text()
    if re.search(r"2018_2022|build_panel\(20(1[89]|2\d)", src):
        leaks.append(f)
check("no development script reads 2018-2022", not leaks, leaks or "none")
oof = pd.read_csv(T / "v22/oof_cases.csv.gz", low_memory=False)
check("risk model / thresholds fitted on years <= 2017 only", oof["year"].max() <= 2017, int(oof["year"].max()))

# ---- final test recomputed from raw cases
P = pd.read_csv(T / "v22_final/cases_pred.csv.gz", low_memory=False)
y, p = P["yield_t_ha"].to_numpy(), P["y_pred"].to_numpy()
male = float(np.mean(np.abs(np.log(p / y))))
male_m1 = float(np.mean(np.abs(P["in_lag1_log"] - np.log(y))))
check("final n = 1020, years 2018-2022", len(P) == 1020 and set(P.year) == set(range(2018, 2023)), len(P))
check("M6-H MALE recomputed (reported 0.1077)", abs(male - 0.1077) < 5e-5, round(male, 5))
check("persistence MALE recomputed (reported 0.1170)", abs(male_m1 - 0.1170) < 5e-5, round(male_m1, 5))
cov = float(((y >= P["y_lo"]) & (y <= P["y_hi"])).mean())
check("interval coverage recomputed (reported 86.1%)", abs(cov - 0.8608) < 5e-4, round(cov, 4))
ape = np.abs(p / y - 1)
ev = (ape > 0.3).astype(int)
veto = P["v22_veto"].astype(str).isin(["True", "1", "1.0"]).to_numpy()
auc = 100 * roc_auc_score(ev, np.where(veto, 1.0, P["v22_risk"]))
check("v2.2 AUROC recomputed (reported 74.12)", abs(auc - 74.12) < 0.01, round(auc, 3))
d = P["v22_decision"].to_numpy()
fa = 100 * ((d == "ACCEPT") & (ev == 1)).sum() / ev.sum()
check("v2.2 false acceptance recomputed (reported 70.67%)", abs(fa - 70.67) < 0.01, round(fa, 3))
rel = ape <= 0.15
fr = 100 * ((d == "FLAG") & rel).sum() / rel.sum()
check("v2.2 false rejection recomputed (reported 0.51%)", abs(fr - 0.51) < 0.01, round(fr, 3))
E = pd.read_csv(T / "v22_final/cases_errors.csv.gz", low_memory=False)
ea = 100 * (E["v22_decision"] == "ACCEPT").mean()
check("entry errors accepted recomputed (reported 0.22%)", abs(ea - 0.22) < 0.01, round(ea, 3))
G = pd.read_csv(T / "v22_final/cases_claims.csv.gz", low_memory=False)
gf = 100 * (G["v22_decision"] == "FLAG").mean()
check("genuine yields flagged recomputed (reported 2.65%)", abs(gf - 2.65) < 0.01, round(gf, 3))
N = pd.read_csv(T / "v22_final/cases_nohist.csv.gz", low_memory=False)
check("no-history cases never FLAG unless vetoed", ((N["v22_decision"] != "FLAG") | N["v22_veto"].astype(str).isin(["True", "1"])).all(),
      N["v22_decision"].value_counts().to_dict())
P21 = pd.read_csv(T / "v22_final/cases_pred_v21.csv.gz", low_memory=False)
a21 = np.abs(P21["y_pred"] / P21["yield_t_ha"] - 1)
fa21 = 100 * ((P21["v21_decision"] == "ACCEPT") & (a21 > 0.3)).sum() / (a21 > 0.3).sum()
check("v2.1 false acceptance recomputed (reported 40.0%)", abs(fa21 - 40.0) < 0.01, round(fa21, 3))

# ---- deployed configuration
from pramana.data.panel import NASA_COLS, SOIL_COLS  # noqa: E402
from pramana.serialization import load_model  # noqa: E402
pr = load_model(ROOT / "models/pramana_v22.joblib")
ref = pr.reference_
check("deployed model has no NASA / SoilGrids values", ref[[c for c in NASA_COLS + SOIL_COLS if c in ref]].isna().all().all(), "all missing")
check("deployed thresholds = engine_v22.yaml", abs(pr.engine_v22.s.tau_flag - 0.24937405302229193) < 1e-12, pr.engine_v22.s.tau_flag)
pd.DataFrame(rows).to_csv(T / "v22_final/audit_checks.csv", index=False)
print(sum(r["result"] == "PASS" for r in rows), "of", len(rows), "checks pass")

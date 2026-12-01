"""Run the whole PRAMANA pipeline from the raw data in data/raw/.

    python run_all.py            # stages 1-6 + offline demo page (timing saved to reports/tables/run_all_timing.csv)
    python run_all.py --from 3   # start at script 03 (needs the outputs of 01-02)

Then:  pytest -q                          (checks)
       uvicorn pramana.api.app:app        (dashboard at http://127.0.0.1:8000)
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = [
    ("01_reproduce_base_paper.py", "Stage 1  reproduce the base paper and test it without leakage"),
    ("02_build_dataset.py", "Stage 2  integrate APY + IMD + NASA POWER + SoilGrids"),
    ("03_train_models.py", "Stage 3  baseline vs enhanced yield model"),
    ("04_evaluate.py", "Stages 4-6  agents + engine: calibrate on 2010-11, evaluate on 2012-14"),
    ("05_build_demo.py", "Dashboard offline demo page"),
    ("06_district_review.py", "District-level field review of flagged cases"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", type=int, default=1, help="first script number to run (1-6)")
    args = ap.parse_args()
    t0 = time.time()
    timing = []
    for i, (script, label) in enumerate(STEPS, start=1):
        if i < args.start:
            continue
        print(f"\n=== {label}  ({script}) ===", flush=True)
        t = time.time()
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / script)], cwd=ROOT)
        if r.returncode != 0:
            sys.exit(f"\n{script} failed (exit code {r.returncode}) - fix the error above and re-run with --from {i}")
        timing.append({"step": script, "seconds": round(time.time() - t, 1)})
        print(f"--- done in {time.time() - t:.0f} s", flush=True)
    total = time.time() - t0
    print(f"\nAll steps finished in {total / 60:.1f} min. Results: reports/RESULTS.md")
    if args.start == 1:              # a full run: record its timing and refresh README/checkpoints with it
        import platform

        import pandas as pd
        timing.append({"step": "total", "seconds": round(total, 1)})
        pd.DataFrame(timing).assign(python=platform.python_version()).to_csv(
            ROOT / "reports" / "tables" / "run_all_timing.csv", index=False)
        sys.path.insert(0, str(ROOT))
        from pramana.evaluation.summary import write_all
        write_all()


if __name__ == "__main__":
    main()

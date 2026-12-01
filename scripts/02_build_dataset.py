"""Stage 2 - build the integrated state-level dataset (crop x state x season x year).

Run:  python scripts/02_build_dataset.py
Out:  data/processed/pramana_state_dataset.csv
      data/processed/apy_implausible_records.csv   (real reporting errors, kept for the audit demo)
      reports/tables/stage2_dataset_summary.csv
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows consoles default to cp1252

import pandas as pd  # noqa: E402

from pramana import config as C  # noqa: E402
from pramana.data.integrate import build  # noqa: E402


def main():
    df, bad, log = build(save=True)
    summary = (df.groupby("crop")
                 .agg(records=("yield_t_ha", "size"), states=("state", "nunique"), seasons=("season", "nunique"),
                      first_year=("year", "min"), last_year=("year", "max"),
                      mean_yield_t_ha=("yield_t_ha", "mean"), median_yield_t_ha=("yield_t_ha", "median"))
                 .reset_index())
    summary.to_csv(C.TABLES / "stage2_dataset_summary.csv", index=False)
    json.dump(log, open(C.TABLES / "stage2_build_log.json", "w"), indent=2, default=str)
    print(json.dumps(log, indent=2, default=str))
    print(summary.round(2).to_string(index=False))
    print(f"\nImplausible records set aside ({len(bad)}):")
    print(bad[["state", "crop", "season", "year", "area_ha", "yield_t_ha", "reason"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()

"""Build the reference data used by the web application (data/app/).

records.csv.gz    every state x crop x season x year record 1997-2025 with the history features the frozen
                  v2.3 system reads: the DES/IDP panel to 2022 (built exactly as in scripts/26) and the
                  2023-24 / 2024-25 UPAg records (built exactly as in scripts/43). NASA POWER, SoilGrids and
                  pesticide columns are dropped (the final system does not use them).
districts.csv.gz  district records used by the Historical agent (project district file <= 2014, DES/IDP after).

Nothing is fitted here; the files only hold official data and features computed from earlier years.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pramana.data.integrate import add_history_features  # noqa: E402
from pramana.data.panel import EXT, NASA_COLS, SOIL_COLS, build_panel, mask_unverified, panel_district  # noqa: E402
from pramana.models.forecasters import add_history_stats  # noqa: E402

EXTRACTS = [EXT / "idp_apy_8crops_1997_2017.csv", EXT / "idp_apy_8crops_2018_2022.csv"]
OUT = ROOT / "data" / "app"


def period(y: int) -> str:
    if y <= 2015:
        return "training"
    if y <= 2017:
        return "development"
    if y <= 2022:
        return "test"
    return "independent"


def main():
    full = build_panel(2022, extracts=EXTRACTS)
    new = pd.read_csv(EXT / "upag" / "upag_compatible_2023_2024.csv")
    last = full[full.year <= 2022].sort_values("year").groupby(["state", "crop", "season"]).tail(1)
    rows = []
    for r in new.itertuples():
        base = last[(last.state == r.state) & (last.crop == r.crop) & (last.season == r.season)]
        if base.empty:
            continue
        b = base.iloc[0].copy()
        for c in full.columns:
            if c not in ("state", "crop", "season", "window", "split") and not c.startswith("soil_"):
                b[c] = np.nan
        b["year"], b["yield_t_ha"], b["split"] = int(r.year), float(r.upag_yield_t_ha), "new"
        b["source"] = "UPAg (DA&FW) state estimate"
        b["record_trusted"], b["record_category"], b["record_issue"] = True, "", ""
        rows.append(b)
    comb = pd.concat([full, pd.DataFrame(rows)], ignore_index=True)
    dist = panel_district(2022, EXTRACTS)
    hist = add_history_stats(add_history_features(comb, district=dist[dist.year <= 2022]))
    upag = hist[hist.year >= 2023].copy()
    upag["rain_missing"] = 1
    rec = mask_unverified(pd.concat([full, upag], ignore_index=True))
    rec = rec.drop(columns=[c for c in NASA_COLS + SOIL_COLS + ["pesticides_national_t"] if c in rec.columns])
    rec["year"] = rec["year"].astype(int)
    rec["period"] = rec["year"].map(period)
    rec = rec.sort_values(["state", "crop", "season", "year"]).reset_index(drop=True)
    OUT.mkdir(parents=True, exist_ok=True)
    rec.to_csv(OUT / "records.csv.gz", index=False)
    dist.to_csv(OUT / "districts.csv.gz", index=False)
    print(f"records: {len(rec)} ({rec.year.min()}-{rec.year.max()}), districts: {len(dist)}")
    print(rec.groupby("period").size().to_dict())


if __name__ == "__main__":
    main()

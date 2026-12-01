"""Stage 12a - extract the post-2014 external data used for the untouched temporal test (2015-2017).

Sources (found and checked in Phase 1; see reports/DATASET_PROVENANCE_REPORT.md):
  IDP   India Data Portal "Crop Wise Area Production Yield" extract (source: DES, MoA&FW; licence ODC-By),
        public GitHub copy: Suryansh2301/crop-prediction @ e72233978f8d825b03ae7a18f0dce2ac74ab9939
  IMD   Sub-divisional monthly rainfall 1901-2017 (data.gov.in), public GitHub copy omkarsgit (Phase 1 notes)
The raw files are read from data/external/raw/ (downloaded with --download from the URLs below if absent).
Only the 8 PRAMANA crops, crop years 1997-2017, are kept: data/external/idp_apy_8crops_1997_2017.csv.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "external" / "raw"
IDP_URL = ("https://raw.githubusercontent.com/Suryansh2301/crop-prediction/e72233978f8d825b03ae7a18f0dce2ac74ab9939/"
           "crop-wise-area-production-yield.csv")
IDP_SHA = "fe10fbf129b3501bbb3d282c7600402a8ed7248c116f2cc9428bc2b573d1d4a9"
IMD_FILE = RAW / "Sub_Division_IMD_2017.csv"
CROPS = {"Rice": "Rice", "Wheat": "Wheat", "Maize": "Maize", "Potato": "Potato", "Sweet Potato": "Sweet potato",
         "Jowar": "Sorghum", "Soyabean": "Soybean", "Tapioca": "Cassava"}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true", help="fetch the IDP copy from GitHub if it is not in data/external/raw")
    a = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    idp = RAW / "crop-wise-area-production-yield.csv"
    if not idp.exists():
        if not a.download:
            sys.exit(f"missing {idp}; run with --download or place the file there")
        import requests
        idp.write_bytes(requests.get(IDP_URL, timeout=300).content)
    assert sha(idp) == IDP_SHA, "IDP copy differs from the checked version"
    d = pd.read_csv(idp, low_memory=False)
    d = d[d["crop_name"].isin(CROPS) & (d["season"] != "Total")].copy()
    d["crop"] = d["crop_name"].map(CROPS)
    d["year"] = d["year"].astype(str).str[:4].astype(int)
    d = d[(d["year"] >= 1997) & (d["year"] <= 2017)]
    out = d[["year", "state_name", "district_name", "crop", "season", "area", "production"]]
    p = ROOT / "data" / "external" / "idp_apy_8crops_1997_2017.csv"
    out.to_csv(p, index=False)
    info = {"idp_source_url": IDP_URL, "idp_source_sha256": IDP_SHA, "extract": str(p.relative_to(ROOT)),
            "extract_sha256": sha(p), "rows": len(out), "imd_file": str(IMD_FILE.relative_to(ROOT)),
            "imd_sha256": sha(IMD_FILE) if IMD_FILE.exists() else "missing"}
    (ROOT / "data" / "external" / "EXTRACT_INFO.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()

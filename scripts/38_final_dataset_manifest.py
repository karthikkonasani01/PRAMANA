"""Final research release: FINAL_DATASET_MANIFEST.csv (files, SHA-256, role in the final primary system, licence,
verification status, redistribution guidance). No data are acquired or changed."""
import hashlib
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GODL = "GODL-India (Gazette, 13 Feb 2017): reuse incl. commercial, with attribution to provider + source + licence"
ROWS = [
 # file, dataset, publisher, role, final_primary_use, spatial, years, licence, verification, redistribution / how to obtain
 ("data/raw/district_apy/crop_production_district.csv", "DES district Area-Production-Yield (APY)", "Directorate of Economics & Statistics (DES), MoA&FW, via data.gov.in",
  "Official yields 1997-2014: training labels, history features, Historical agent", "YES", "district -> aggregated to state x crop x season", "1997-2014", GODL,
  "VERIFIED: byte-identical to 3 public copies; totals agree with IDP for 97-98% of keys", "Redistributable with attribution; original at data.gov.in (APY district-wise crop production)"),
 ("data/external/idp_apy_8crops_1997_2017.csv", "India Data Portal APY extract, 8 crops (DES)", "India Data Portal (ISB/Bharti Institute); source DES",
  "Official yields 2015-2017 (development) and district history", "YES", "district -> state", "1997-2017", "ODC-By (as named on the IDP dataset page)",
  "VERIFIED: raw copy SHA-256 pinned (fe10fbf1...); 99.2% of state yields within 1% of project data on overlap", "Redistributable with attribution; re-create with scripts/12a_extract_external.py --download"),
 ("data/external/idp_apy_8crops_2018_2022.csv", "India Data Portal APY extract, 8 crops, 2018-2022", "India Data Portal; source DES",
  "Official yields 2018-2022: v2.2 final test = v2.3 previously seen regression benchmark", "YES (evaluation only)", "district -> state", "2018-2022", "ODC-By",
  "VERIFIED: extracted from the pinned raw copy after the v2.2 freeze (scripts/26_v22_final_test.py)", "Redistributable with attribution; re-create with scripts/26_v22_final_test.py"),
 ("data/external/raw/crop-wise-area-production-yield.csv", "India Data Portal raw APY file (all crops)", "India Data Portal; source DES",
  "Source of both IDP extracts (56 MB, gitignored)", "SOURCE ONLY", "district", "1997-2022", "ODC-By",
  "VERIFIED by SHA-256 on every extraction", "Not in the repository; download with scripts/12a_extract_external.py --download (pinned GitHub copy, SHA-checked)"),
 ("data/raw/imd_rainfall/subdiv_rainfall_1901_2015.csv", "IMD sub-division monthly rainfall 1901-2015", "India Meteorological Department via data.gov.in",
  "Season rainfall and normals for 1997-2014 records (Weather agent evidence; not a predictor or risk input)", "YES (evidence only)", "36 IMD sub-divisions -> state mean", "1901-2015", GODL,
  "VERIFIED: byte-identical to 2 public copies", "Redistributable with attribution; data.gov.in"),
 ("data/external/raw/Sub_Division_IMD_2017.csv", "IMD sub-division monthly rainfall 1901-2017", "India Meteorological Department via data.gov.in",
  "Season rainfall for 2015-2017 records (Weather agent evidence)", "YES (evidence only)", "sub-division -> state", "1901-2017", GODL,
  "VERIFIED: values identical to the 1901-2015 release on overlap", "Redistributable with attribution; data.gov.in. NO compatible release after 2017: 2018+ rainfall is missing"),
 ("data/raw/ecocrop/EcoCrop_DB.csv", "FAO ECOCROP crop requirement database (OpenCLIM copy)", "FAO; copy published by the OpenCLIM project",
  "Crop Requirement agent ranges (configs/crop_requirements.yaml)", "YES (agent thresholds)", "crop-level (no location)", "n/a", "FAO terms: NOT re-verified",
  "Copy VERIFIED byte-identical to the OpenCLIM repository; licence UNVERIFIED", "Do not redistribute the raw file until the licence is confirmed; obtain from FAO ECOCROP / OpenCLIM ecocrop GitHub repository"),
 ("data/processed/pramana_state_dataset.csv", "PRAMANA integrated state dataset 1997-2014", "Derived (this project)",
  "Built from APY + IMD (+ excluded NASA/SoilGrids columns, masked in v2.2+)", "YES (derived)", "state x crop x season", "1997-2014", "Derived; inherits input licences",
  "Reproducible from raw files (run_all.py stage 02)", "Redistributable as derived work with source attribution"),
 ("data/processed/panel_v22_dev_1997_2017.csv.gz", "PRAMANA v2.2 development panel 1997-2017", "Derived (this project)",
  "Development data for M6-H, intervals, risk model and thresholds", "YES (derived)", "state x crop x season", "1997-2017", "Derived; inherits input licences",
  "Reproducible (run_all.py stage 19); content identical across clean runs", "Redistributable as derived work with source attribution"),
 ("data/raw/base_kaggle/yield_df.csv", "Kaggle Crop Yield Prediction Dataset (patelris)", "Kaggle user patelris; values from FAOSTAT and World Bank",
  "Base-paper reproduction only", "NO (base-paper reproduction)", "country", "1990-2013", "UNVERIFIED (no licence visible on any reachable page)",
  "Copy VERIFIED byte-identical to 4 public copies; licence UNVERIFIED", "Do not redistribute; readers download from kaggle.com/datasets/patelris/crop-yield-prediction-dataset"),
 ("data/raw/base_kaggle/yield.csv", "Kaggle (FAOSTAT yield table)", "FAOSTAT via Kaggle", "Base-paper reproduction only", "NO", "country", "1961-2016", "UNVERIFIED", "Copy verified; licence UNVERIFIED", "Do not redistribute; obtain from Kaggle or FAOSTAT"),
 ("data/raw/base_kaggle/pesticides.csv", "Kaggle (FAOSTAT pesticide use)", "FAOSTAT via Kaggle", "Base-paper reproduction; national series present in the panel but used by no final model", "NO", "country", "1990-2016", "UNVERIFIED", "Copy verified; licence UNVERIFIED", "Do not redistribute; obtain from Kaggle or FAOSTAT"),
 ("data/raw/base_kaggle/rainfall.csv", "Kaggle (World Bank rainfall)", "World Bank via Kaggle", "Base-paper reproduction only", "NO", "country", "1985-2017", "UNVERIFIED", "Copy verified; licence UNVERIFIED", "Do not redistribute; obtain from Kaggle / World Bank"),
 ("data/raw/base_kaggle/temp.csv", "Kaggle (temperature)", "Kaggle compilation", "Base-paper reproduction only", "NO", "country/city", "1743-2013", "UNVERIFIED", "Copy verified; licence UNVERIFIED", "Do not redistribute; obtain from Kaggle"),
 ("data/raw/nasa_power/nasa_power_state_season_1995_2015.csv", "NASA POWER monthly point weather", "NASA Langley POWER project",
  "EXCLUDED from v2.2 / v2.3 (masked); used only in v1/v2.1 archives", "NO (excluded)", "1-3 points per state", "1995-2015", "Open; citation requested (NASA POWER)",
  "UNVERIFIED: re-fetch blocked; never independently re-acquired", "Re-acquire with scripts/verify_refetch.py on an internet-connected machine"),
 ("data/raw/soilgrids/soilgrids_points_0_30cm.csv", "SoilGrids 2.0 point means 0-30 cm", "ISRIC World Soil Information",
  "EXCLUDED from v2.2 / v2.3 (masked); user soil tests are the only soil evidence", "NO (excluded)", "points -> state mean", "static", "CC BY 4.0",
  "UNVERIFIED and FLAGGED: recorded REST download conflicts with ISRIC's REST pause notice", "Rebuild from ISRIC WCS / files.isric.org rasters before any reuse"),
 ("data/raw/imd_rainfall/district_rainfall_normal.csv", "IMD district rainfall normals", "IMD via data.gov.in", "Not read by any code", "NO (unused)", "district", "normals", GODL, "present", "data.gov.in"),
 ("data/processed/apy_implausible_records.csv", "Official records with implausible yields (v1 review)", "Derived (this project)", "v1 district review examples", "NO (v1 only)", "district", "1997-2014", "Derived", "Reproducible", "Redistributable as derived work"),
]


def main():
    import subprocess
    tracked = set(subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True).stdout.split("\n"))
    known = pd.read_csv(ROOT / "reports" / "DATASET_MANIFEST.csv").set_index("file")["years"].to_dict()
    out = []
    for r in ROWS:
        r = list(r)
        if r[0] in known and isinstance(known[r[0]], str):
            r[6] = known[r[0]]                      # years as measured by scripts/00_dataset_manifest.py
        f = ROOT / r[0]
        sha = hashlib.sha256(f.read_bytes()).hexdigest() if f.exists() else ("fe10fbf129b3501bbb3d282c7600402a8ed7248c116f2cc9428bc2b573d1d4a9" if "crop-wise" in r[0] else "")
        out.append({"file": r[0], "dataset": r[1], "publisher": r[2], "role": r[3], "used_in_final_primary_system": r[4], "spatial_level": r[5],
                    "years": r[6], "licence": r[7], "verification_status": r[8], "redistribution_and_how_to_obtain": r[9],
                    "sha256": sha, "bytes": f.stat().st_size if f.exists() else "", "tracked_in_git": r[0] in tracked})
    pd.DataFrame(out).to_csv(ROOT / "FINAL_DATASET_MANIFEST.csv", index=False)
    print(pd.DataFrame(out)[["file", "years", "used_in_final_primary_system", "tracked_in_git"]].to_string(index=False))


if __name__ == "__main__":
    main()

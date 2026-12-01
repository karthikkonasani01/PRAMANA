"""Re-download ISRIC SoilGrids topsoil properties and rebuild data/raw/soilgrids/soilgrids_points_0_30cm.csv.

    python scripts/fetch_soilgrids.py                  # writes ...refetched.csv next to the shipped file and compares
    python scripts/fetch_soilgrids.py --overwrite      # replaces the shipped file
    python scripts/fetch_soilgrids.py --search-offsets # ignore the recorded soil locations and search again
                                                       # (use this after adding new points)

SoilGrids allows about 5 requests a minute, so the run takes roughly 12 minutes; answers are cached in
data/raw/soilgrids/cache/. Definitions: pramana/data/soilgrids.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import requests  # noqa: E402

from pramana import config as C  # noqa: E402
from pramana.data import soilgrids as SG  # noqa: E402
from pramana.data.sampling_points import POINTS  # noqa: E402

CACHE = C.SOILGRIDS.parent / "cache"
PAUSE_S = 12.5            # fair-use limit: 5 requests per minute


def query(lat: float, lon: float, retries: int = 5):
    f = CACHE / f"{lat}_{lon}.json"
    if f.exists():
        return SG.aggregate(json.loads(f.read_text()))
    for attempt in range(retries):
        try:
            r = requests.get(SG.request_url(lat, lon), timeout=180)
            time.sleep(PAUSE_S)
            if r.status_code == 200:
                js = r.json()
                CACHE.mkdir(parents=True, exist_ok=True)
                f.write_text(json.dumps(js))
                return SG.aggregate(js)
            print(f"  HTTP {r.status_code}, retrying", flush=True)
        except requests.RequestException as e:
            print(f"  {e.__class__.__name__}, retrying", flush=True)
        time.sleep(30 * (attempt + 1))
    raise SystemExit(f"SoilGrids did not answer for {lat},{lon}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--search-offsets", action="store_true")
    args = ap.parse_args()

    lines = [SG.csv_header()]
    for i, (state, lat0, lon0, soil_lat, soil_lon) in enumerate(POINTS, 1):
        tries = ([(round(lat0 + a, 4), round(lon0 + b, 4)) for a, b in SG.OFFSETS]
                 if args.search_offsets else [(soil_lat, soil_lon)])
        for lat, lon in tries:
            print(f"[{i:2d}/{len(POINTS)}] {state} ({lat}, {lon})", flush=True)
            values = query(lat, lon)
            if values is not None:
                lines.append(SG.csv_row(state, lat0, lon0, lat, lon, values))
                break
        else:
            print(f"  no soil data near {lat0}, {lon0} - add another offset or move the point", flush=True)

    out = C.SOILGRIDS if args.overwrite else C.SOILGRIDS.with_suffix(".refetched.csv")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nwrote {out} ({len(lines) - 1} rows)")
    if not args.overwrite and C.SOILGRIDS.exists():
        same = hashlib.sha256(out.read_bytes()).hexdigest() == hashlib.sha256(C.SOILGRIDS.read_bytes()).hexdigest()
        print(f"Byte-identical to the shipped file: {same}")


if __name__ == "__main__":
    main()

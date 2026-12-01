"""Re-download NASA POWER weather and rebuild data/raw/nasa_power/nasa_power_state_season_1995_2015.csv.

    python scripts/fetch_nasa_power.py              # writes ...refetched.csv next to the shipped file and compares
    python scripts/fetch_nasa_power.py --overwrite  # replaces the shipped file

53 requests (one per sampling point, 1995-2016), cached in data/raw/nasa_power/cache/ so an interrupted run
resumes. Definitions: pramana/data/nasa_power.py. NASA occasionally reprocesses POWER data; if the comparison
shows small differences, the API version printed below has changed since our download (v2.10.1).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import requests  # noqa: E402

from pramana import config as C  # noqa: E402
from pramana.data import nasa_power as NP  # noqa: E402
from pramana.data.sampling_points import POINTS, states_in_order  # noqa: E402

OUT_DIR = C.NASA_POWER.parent
CACHE = OUT_DIR / "cache"


def download(lat: float, lon: float, retries: int = 5) -> dict:
    f = CACHE / f"{lat}_{lon}.json"
    if f.exists():
        return json.loads(f.read_text())
    for attempt in range(retries):
        try:
            r = requests.get(NP.request_url(lat, lon), timeout=120)
            if r.status_code == 200:
                js = r.json()
                CACHE.mkdir(parents=True, exist_ok=True)
                f.write_text(json.dumps(js))
                return js
            print(f"  HTTP {r.status_code}, retrying", flush=True)
        except requests.RequestException as e:
            print(f"  {e.__class__.__name__}, retrying", flush=True)
        time.sleep(5 * (attempt + 1))
    raise SystemExit(f"NASA POWER did not answer for {lat},{lon}")


def compare(new: Path, old: Path) -> None:
    if not old.exists():
        return
    a, b = pd.read_csv(old), pd.read_csv(new)
    same = hashlib.sha256(old.read_bytes()).hexdigest() == hashlib.sha256(new.read_bytes()).hexdigest()
    print(f"\nByte-identical to the shipped file: {same}")
    if not same and a.shape == b.shape:
        diff = (a.select_dtypes("number") - b.select_dtypes("number")).abs().max()
        print("Largest absolute difference per column:\n" + diff[diff > 0].to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--overwrite", action="store_true", help="replace the shipped file")
    args = ap.parse_args()

    params = {}
    for i, (state, lat, lon, _, _) in enumerate(POINTS, 1):
        print(f"[{i:2d}/{len(POINTS)}] {state} ({lat}, {lon})", flush=True)
        js = download(lat, lon)
        params[(lat, lon)] = js["properties"]["parameter"]
        if i == 1:
            print(f"  API version: {js.get('header', {}).get('api', {}).get('version', 'unknown')}")

    lines = [NP.csv_header()]
    for state in states_in_order():
        pts = [params[(la, lo)] for s, la, lo, _, _ in POINTS if s == state]
        for year in range(NP.FIRST_YEAR, NP.LAST_YEAR + 1):
            lines.append(NP.csv_row(state, year, NP.state_values(pts, year)))
    out = C.NASA_POWER if args.overwrite else C.NASA_POWER.with_suffix(".refetched.csv")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nwrote {out} ({len(lines) - 1} rows)")
    if not args.overwrite:
        compare(out, C.NASA_POWER)


if __name__ == "__main__":
    main()

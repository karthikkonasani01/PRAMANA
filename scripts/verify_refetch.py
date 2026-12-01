"""Independent re-fetch of NASA POWER and ISRIC SoilGrids into a separate verification folder.

    python scripts/verify_refetch.py                 # both sources
    python scripts/verify_refetch.py --only nasa     # or --only soil

Never touches data/raw/. Everything goes to data/verification/<UTC timestamp>/:
    nasa/<lat>_<lon>.json, soil/<lat>_<lon>.json   raw API responses, exactly as received
    requests.csv                                    URL, UTC time, HTTP status, bytes, SHA-256 of every response
    nasa_power_state_season_refetched.csv           rebuilt with the same rules as the shipped file
    soilgrids_points_refetched.csv
    comparison.json                                 per-column max |difference|, share of cells within tolerance
    errors.txt                                      exact error text for anything that failed

Tolerances: values are compared after the shipped rounding; NASA reprocesses POWER occasionally,
so differences are reported, not hidden. SoilGrids requests are paced at 5 per minute (fair use).
Run this on a machine with normal internet access (the cloud build environment refuses these hosts).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pramana import config as C  # noqa: E402
from pramana.data import nasa_power as NP  # noqa: E402
from pramana.data import soilgrids as SG  # noqa: E402
from pramana.data.sampling_points import POINTS, states_in_order  # noqa: E402


def get(url: str, out: Path, log: list, errors: list, timeout: int = 180):
    import requests
    t = datetime.now(timezone.utc).isoformat(timespec="seconds")
    try:
        r = requests.get(url, timeout=timeout)
        body = r.content
        log.append({"utc": t, "url": url, "status": r.status_code, "bytes": len(body),
                    "sha256": hashlib.sha256(body).hexdigest(), "file": out.name})
        if r.status_code != 200:
            errors.append(f"{t} HTTP {r.status_code} {url}\n{body[:300]!r}")
            return None
        out.write_bytes(body)
        return json.loads(body)
    except Exception as e:  # noqa: BLE001 - record the exact error, never invent a value
        log.append({"utc": t, "url": url, "status": "ERROR", "bytes": 0, "sha256": "", "file": ""})
        errors.append(f"{t} {e.__class__.__name__}: {e} ({url})")
        return None


def compare(shipped: Path, new: Path, keys: list, tol: dict) -> dict:
    a, b = pd.read_csv(shipped), pd.read_csv(new)
    m = a.merge(b, on=keys, how="outer", suffixes=("_shipped", "_refetched"), indicator=True)
    res = {"rows_shipped": len(a), "rows_refetched": len(b), "rows_only_in_one": int((m["_merge"] != "both").sum()),
           "byte_identical": hashlib.sha256(shipped.read_bytes()).hexdigest() == hashlib.sha256(new.read_bytes()).hexdigest(),
           "columns": {}}
    both = m[m["_merge"] == "both"]
    for col in a.columns:
        if col in keys or a[col].dtype.kind not in "if":
            continue
        x, y = both[f"{col}_shipped"].to_numpy(float), both[f"{col}_refetched"].to_numpy(float)
        diff = np.abs(x - y)
        t = tol.get(col, 1e-9)
        res["columns"][col] = {"max_abs_diff": float(np.nanmax(diff)) if len(diff) else None,
                               "share_within_tolerance": float(np.nanmean(diff <= t)) if len(diff) else None,
                               "tolerance": t}
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=["nasa", "soil"])
    a = ap.parse_args()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = ROOT / "data" / "verification" / stamp
    out.mkdir(parents=True)
    log, errors, report = [], [], {"started_utc": stamp, "python": sys.version.split()[0]}

    if a.only in (None, "nasa"):
        (out / "nasa").mkdir()
        params = {}
        for i, (state, lat, lon, _, _) in enumerate(POINTS, 1):
            print(f"NASA [{i:2d}/{len(POINTS)}] {state} ({lat}, {lon})", flush=True)
            js = get(NP.request_url(lat, lon), out / "nasa" / f"{lat}_{lon}.json", log, errors)
            if js:
                params[(lat, lon)] = js["properties"]["parameter"]
                report.setdefault("nasa_api_version", js.get("header", {}).get("api", {}).get("version", "unknown"))
        if len(params) == len(POINTS):
            lines = [NP.csv_header()]
            for state in states_in_order():
                pts = [params[(la, lo)] for s, la, lo, _, _ in POINTS if s == state]
                for year in range(NP.FIRST_YEAR, NP.LAST_YEAR + 1):
                    lines.append(NP.csv_row(state, year, NP.state_values(pts, year)))
            f = out / "nasa_power_state_season_refetched.csv"
            f.write_text("\n".join(lines) + "\n", encoding="utf-8")
            # tolerance = half a unit of the last decimal written in the shipped file
            report["nasa"] = compare(C.NASA_POWER, f, ["state", "year"], tol={c: 0.5 * 10 ** -k for c, k in NP.COLUMNS})
        else:
            report["nasa"] = f"incomplete: {len(params)} of {len(POINTS)} points answered - see errors.txt"

    if a.only in (None, "soil"):
        (out / "soil").mkdir()
        lines = [SG.csv_header()]
        for i, (state, lat0, lon0, slat, slon) in enumerate(POINTS, 1):
            print(f"SoilGrids [{i:2d}/{len(POINTS)}] {state} ({slat}, {slon})", flush=True)
            js = get(SG.request_url(slat, slon), out / "soil" / f"{slat}_{slon}.json", log, errors)
            time.sleep(12.5)
            v = SG.aggregate(js) if js else None
            if v is not None:
                lines.append(SG.csv_row(state, lat0, lon0, slat, slon, v))
        f = out / "soilgrids_points_refetched.csv"
        f.write_text("\n".join(lines) + "\n", encoding="utf-8")
        report["soil"] = compare(C.SOILGRIDS, f, ["state", "lat", "lon"],
                                 tol={k: 0.5 * 10 ** -d for k, d in SG.DECIMALS.items()})

    pd.DataFrame(log).to_csv(out / "requests.csv", index=False)
    (out / "errors.txt").write_text("\n".join(errors) if errors else "no errors\n")
    report["finished_utc"] = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    (out / "comparison.json").write_text(json.dumps(report, indent=1, default=str))
    print(f"\nEvidence written to {out}")
    print(json.dumps(report, indent=1, default=str)[:3000])


if __name__ == "__main__":
    main()

"""Runtime and memory benchmark of the deployed v2.2 system (Task 9). Output: reports/tables/v22_final/runtime_benchmark.json"""
import json
import platform
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pramana import config as C  # noqa: E402
from pramana.serialization import load_model  # noqa: E402


def rss_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1024 if platform.system() != "Darwin" else r / 1024 / 1024


def main():
    out = {"platform": f"{platform.system()} {platform.machine()}", "python": platform.python_version(), "rss_start_mb": rss_mb()}
    t = time.perf_counter(); pr = load_model(C.MODELS_DIR / "pramana_v22.joblib"); out["model_load_s"] = time.perf_counter() - t
    out["model_file_mb"] = (C.MODELS_DIR / "pramana_v22.joblib").stat().st_size / 1e6
    d = pd.read_csv(C.ROOT / "data" / "processed" / "panel_v22_dev_1997_2017.csv.gz")
    reqs = d[d.year >= 2013].sample(60, random_state=1)[["crop", "state", "season", "year"]].to_dict("records")
    reqs = [{**r, "year": int(r["year"])} for r in reqs]
    pr.verify_case(reqs[0])                                   # warm-up
    lat = []
    for r in reqs:
        t = time.perf_counter(); pr.verify_case(r); lat.append(1000 * (time.perf_counter() - t))
    out["single_case_verify_ms"] = {"n": len(lat), "median": float(np.median(lat)), "p95": float(np.percentile(lat, 95)), "max": float(max(lat))}
    batch = d[d.year == 2017]
    t = time.perf_counter()
    cand = pr.candidates(batch); tab = pr.agent_table(batch, cand=cand); pr.engine_v22.score_table(tab)
    dt = time.perf_counter() - t
    out["batch"] = {"records": len(batch), "seconds": dt, "records_per_second": len(batch) / dt}
    out["rss_peak_mb"] = rss_mb()
    p = C.REPORTS / "tables" / "v22_final" / "runtime_benchmark.json"
    p.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

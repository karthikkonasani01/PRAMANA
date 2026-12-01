"""Build dashboard/pramana_demo.html: the dashboard with precomputed results embedded,
so it can be opened without running the API (for slides, sharing, or a quick look).

Run:  python scripts/05_build_demo.py      (after 04_evaluate.py)
"""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows consoles default to cp1252

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pramana import config as C  # noqa: E402
from pramana.api.app import PRESETS, _clean, case as api_case, meta as api_meta, results as api_results, verify as api_verify, VerifyRequest  # noqa: E402

PER_CROP = 14
FIGS = ["stage6_decisions_by_scenario.png", "stage6_methods_comparison.png", "stage6_contradiction_types.png",
        "stage6_risk_coverage.png", "stage1_protocols.png"]


def main():
    d = pd.read_csv(C.INTEGRATED)
    test = d[d.split == "test"]
    rng = np.random.default_rng(3)
    picks = []
    for crop, g in test.groupby("crop"):
        g = g.sample(frac=1, random_state=int(rng.integers(1e6))).drop_duplicates(["state"])
        picks.append(g.head(PER_CROP))
    picks = pd.concat(picks)
    cases = {}
    for _, r in picks.iterrows():
        k = f"{r.crop}|{r.state}|{r.season}|{int(r.year)}"
        req = VerifyRequest(crop=r.crop, state=r.state, season=r.season, year=int(r.year))
        cases[k] = {"case": api_case(r.crop, r.state, r.season, int(r.year)),
                    "verify": json.loads(api_verify(req).body)}
    presets = []
    for p in PRESETS:
        q = p["request"]
        res = json.loads(api_verify(VerifyRequest(**q)).body)
        presets.append({"preset": p, "result": res})
        k = f"{q['crop']}|{q['state']}|{q['season']}|{q['year']}"
        if k not in cases:
            cases[k] = {"case": api_case(q["crop"], q["state"], q["season"], q["year"]), "verify": res}

    m = api_meta()
    keys = [k.split("|") for k in cases]
    m["crops"] = sorted({k[0] for k in keys})
    m["states"] = sorted({k[1] for k in keys})
    m["years"] = sorted({int(k[3]) for k in keys})
    combos = {}
    for c, s, se, _ in keys:
        combos.setdefault(s, {}).setdefault(c, [])
        if se not in combos[s][c]:
            combos[s][c].append(se)
    m["combos"] = combos
    figures = {f: "data:image/png;base64," + base64.b64encode((C.FIGURES / f).read_bytes()).decode() for f in FIGS
               if (C.FIGURES / f).exists()}
    demo = _clean({"meta": m, "presets": presets, "cases": cases, "results": api_results(), "figures": figures})

    html = (C.ROOT / "dashboard" / "index.html").read_text(encoding="utf-8")
    payload = json.dumps(demo, separators=(",", ":")).replace("</", "<\\/")
    html = html.replace("<script>\n\"use strict\";", f"<script>window.PRAMANA_DEMO={payload};</script>\n<script>\n\"use strict\";", 1)
    out = C.ROOT / "dashboard" / "pramana_demo.html"
    out.write_text(html, encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size/1e6:.2f} MB) with {len(cases)} cases and {len(presets)} presets")
    pd.DataFrame([{"cases": len(cases), "presets": len(presets), "size_mb": round(out.stat().st_size / 1e6, 2)}]).to_csv(
        C.TABLES / "stage7_demo_page.csv", index=False)


if __name__ == "__main__":
    main()

"""Browser end-to-end test of the 3D web app against the live API (Playwright, Chromium/Chrome).

    uvicorn pramana.api.app:app --port 8765 &
    python tests/e2e/browser_e2e.py --base http://127.0.0.1:8765 [--chrome /usr/bin/google-chrome]

Fills the real form for four cases that together must produce ACCEPT, REVIEW and FLAG, checks the decision
badge shown on the page against /api/verify, and saves screenshots to reports/screenshots/.
Not part of the default pytest run (needs a browser and a running server).
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path(__file__).resolve().parents[2] / "reports" / "screenshots"
CASES = [
    ("arunachal_rice_2013", {"state": "Arunachal Pradesh", "crop": "Rice", "season": "Kharif", "year": 2013}),
    ("karnataka_sweet_potato_2013", {"state": "Karnataka", "crop": "Sweet potato", "season": "Whole Year", "year": 2013}),
    ("jk_potato_kharif_2014", {"state": "Jammu and Kashmir", "crop": "Potato", "season": "Kharif", "year": 2014}),
    ("punjab_wheat_claim_45", {"state": "Punjab", "crop": "Wheat", "season": "Rabi", "year": 2013, "candidate_yield": 45.0}),
]


def api_decision(base, case):
    req = urllib.request.Request(base + "/api/verify", data=json.dumps({**case, "save": False}).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=120).read())["decision"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8765")
    ap.add_argument("--chrome", default=None)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    results, ok = [], True
    with sync_playwright() as p:
        kw = {"args": ["--no-sandbox", "--use-gl=swiftshader", "--enable-unsafe-swiftshader"]}
        if a.chrome:
            kw["executable_path"] = a.chrome
        b = p.chromium.launch(**kw)
        page = b.new_page(viewport={"width": 1366, "height": 900})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(a.base + "/", wait_until="networkidle", timeout=120000)
        page.wait_for_timeout(2500)
        page.screenshot(path=str(OUT / "01_home.png"))
        for name, case in CASES:
            expected = api_decision(a.base, case)
            page.goto(a.base + "/#/check", wait_until="networkidle", timeout=120000)
            page.wait_for_selector("#state option", state="attached", timeout=60000)
            page.select_option("#state", label=case["state"])
            page.wait_for_timeout(400)
            page.select_option("#crop", label=case["crop"])
            page.wait_for_timeout(400)
            page.select_option("#season", label=case["season"])
            page.wait_for_timeout(400)
            page.select_option("#year", label=str(case["year"]))
            if "candidate_yield" in case:
                page.fill("#cand", str(case["candidate_yield"]))
            page.click("#go")
            page.wait_for_url("**/#/run/**", timeout=120000)
            page.wait_for_selector(".yield-big .badge", timeout=120000)
            page.wait_for_timeout(1200)
            shown = page.inner_text(".yield-big .badge").strip().upper()
            has_risk = page.locator(".riskbar").count() > 0
            page.screenshot(path=str(OUT / f"run_{name}.png"), full_page=True)
            good = expected in shown and has_risk
            ok &= good
            results.append({"case": name, "api_decision": expected, "page_badge": shown, "risk_gauge_shown": has_risk, "pass": good})
        page.goto(a.base + "/#/results", wait_until="networkidle", timeout=120000)
        page.wait_for_timeout(2000)
        page.screenshot(path=str(OUT / "results_page.png"), full_page=True)
        v2_panel = page.locator("text=v2.1 on untouched years").count() > 0
        page.goto(a.base + "/classic", wait_until="networkidle", timeout=120000)
        page.wait_for_timeout(1500)
        page.screenshot(path=str(OUT / "classic_dashboard.png"))
        b.close()
    covered = {r["api_decision"] for r in results}
    summary = {"cases": results, "decisions_covered": sorted(covered), "results_page_v2_panel": v2_panel, "page_errors": errors,
               "all_pass": bool(ok and v2_panel and not errors and covered == {"ACCEPT", "REVIEW", "FLAG"})}
    (OUT / "e2e_result.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    sys.exit(0 if summary["all_pass"] else 1)


if __name__ == "__main__":
    main()

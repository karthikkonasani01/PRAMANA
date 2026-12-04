"""Run the whole PRAMANA pipeline (v1 stages + v2 validation) from the raw data.

    python run_all.py                 # everything (about 25-35 min on a laptop)
    python run_all.py --from 07       # start at a stage id (see STAGES)
    python run_all.py --only 10 13    # run selected stages
    python run_all.py --smoke         # quick check (< 2 min): checksums, dataset build, tests of the saved models

The frozen independent benchmark (data/benchmark/) is NEVER rebuilt by this runner; stage 08 only verifies
its SHA-256 (rebuild it deliberately with `python scripts/08_build_benchmark.py` and record why).
Network downloads are never triggered: NASA POWER / SoilGrids re-fetching is a separate, manual step
(`python scripts/verify_refetch.py`), and stage 12a uses the committed extract in data/external/.
Afterwards:  pytest -q   |   uvicorn pramana.api.app:app   (web app at http://127.0.0.1:8000)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STAGES = [
    ("00", ["00_dataset_manifest.py", "--check"], "Raw-data checksums against reports/DATASET_MANIFEST.csv"),
    ("01", ["01_reproduce_base_paper.py"], "Base paper reproduction and leakage-aware re-tests"),
    ("01b", ["01b_base_paper_investigation.py"], "Base-paper MAE discrepancy and twin-leakage investigation"),
    ("02", ["02_build_dataset.py"], "Integrated state x crop x season x year dataset"),
    ("02b", ["02b_integration_checks.py"], "Integration and season-alignment checks"),
    ("02m", ["00_dataset_manifest.py"], "Dataset manifest and data dictionary"),
    ("03", ["03_train_models.py"], "v1 yield models (baseline, weather+soil, enhanced)"),
    ("03b", ["03b_model_selection_cv.py"], "Rolling-origin model selection, years 2004-2011"),
    ("03c", ["03c_model_comparison.py"], "M0-M6 comparison, bootstrap CIs, rolling origin 2005-2014"),
    ("03d", ["03d_cv_significance.py"], "Significance on tuning years + M6 feature-group ablation"),
    ("04", ["04_evaluate.py"], "v1 engine: calibration 2010-11, evaluation 2012-14 (kept for comparison)"),
    ("05", ["05_build_demo.py"], "Offline demo page (precomputed, v1)"),
    ("06", ["06_district_review.py"], "Automated district-level review of flagged cases"),
    ("07", ["07_rolling_oof_cases.py"], "Rolling-origin OOF verification cases 2004-2011"),
    ("08", ["verify_benchmark"], "Frozen independent benchmark: verify SHA-256 (never rebuilt here)"),
    ("09", ["09_verifiers_and_calibration.py"], "Verifiers V0-V8 on OOF; v2 engine calibration"),
    ("09b", ["09b_claim_gate.py"], "v2.1 claim gate selected on OOF years"),
    ("10", ["10_independent_validation.py"], "Frozen-benchmark evaluation of all verifiers"),
    ("11", ["11_robustness.py"], "Ablation, sensitivity, noise, leave-one-state-out"),
    ("12a", ["12a_extract_external.py"], "External 2015-2017 extract (skipped if present)"),
    ("12", ["12_untouched_2015_2017.py"], "Untouched temporal test 2015-2017"),
    ("13", ["13_write_reports.py"], "Write v2 reports and run manifest from the tables"),
    # ---- v2.2 (FINAL_*.md). 2018-2022 are read only by stage 26, which checks FREEZE_v22.json first.
    ("19", ["19_v22_panel.py"], "v2.2 development panel 1997-2017 (IDP 2015-2017, rainfall missing where absent)"),
    ("20", ["20_v22_predictors.py"], "v2.2 predictor comparison, nested rolling origin 2004-2017"),
    ("21", ["21_v22_intervals.py"], "v2.2 interval calibration variants 2008-2017"),
    ("22", ["22_v22_oof_tables.py"], "v2.2 rolling-origin agent tables 2004-2017"),
    ("23", ["23_v22_verifiers.py"], "v2.2 risk targets, verifier comparison, engine adoption 2008-2017"),
    ("24", ["24_v22_sensitivity.py"], "v2.2 rule-constant sensitivity 2014-2017"),
    ("25", ["check_v22_freeze"], "Refit the frozen v2.2 system and compare with FREEZE_v22.json (freeze not overwritten)"),
    ("26", ["check_v22_final"], "Re-run the 2018-2022 final test and compare with the committed results"),
    # ---- v2.3 verification engine (VERIFICATION_*.md). 2018-2022 is a previously seen regression benchmark.
    ("30", ["30_v23_root_cause.py"], "v2.3 root cause of the v2.2 acceptance failure"),
    ("31", ["31_v23_verifier_candidates.py"], "v2.3 verifier candidates V0-V6, forward chaining 2008-2017, evidence removal"),
    ("32", ["32_v23_rain_stress.py"], "v2.3 rainfall stress test S1 (reproduces the v2.2 mechanism)"),
    ("33", ["33_v23_select.py"], "v2.3 selection rule (with the documented amendment)"),
    ("34", ["check_v23_freeze"], "Refit the frozen v2.3 verifier and compare with FREEZE_v23.json (freeze not overwritten)"),
    ("35", ["check_v23_benchmark"], "v2.3 regression benchmark 2018-2022 (previously seen); from tag v2.3-freeze-2 if frozen code changed"),
    ("36", ["36_v23_figures.py"], "v2.3 figures"),
    # ---- final research release
    ("37", ["37_release_audit.py"], "Release audit: recompute every quoted v2.3 figure from case-level files"),
    ("38", ["38_final_dataset_manifest.py"], "FINAL_DATASET_MANIFEST.csv"),
]


def check_v23_benchmark() -> int:
    """Run scripts/35 here if FREEZE_v23 is intact; otherwise (release fixes changed frozen code) run it from tag
    v2.3-freeze-2 in a git worktree, compare with the committed tables, and confirm that the current engine gives the
    same model-prediction and claim decisions on the saved cases."""
    import hashlib
    import shutil
    import tempfile
    import pandas as pd
    frozen = json.loads((ROOT / "FREEZE_v23.json").read_text())["sha256"]
    changed = [f for f, h in frozen.items() if hashlib.sha256((ROOT / f).read_bytes()).hexdigest() != h]
    if not changed:
        return subprocess.run([sys.executable, str(ROOT / "scripts" / "35_v23_regression_benchmark.py")], cwd=ROOT).returncode
    print("frozen v2.3 files changed (" + ", ".join(changed) + "): re-running the benchmark from tag v2.3-freeze-2")
    wt = Path(tempfile.mkdtemp(prefix="pramana_v23_"))
    subprocess.run(["git", "worktree", "add", "--detach", str(wt), "v2.3-freeze-2"], cwd=ROOT, check=True)
    try:
        rc = subprocess.run([sys.executable, str(wt / "scripts" / "35_v23_regression_benchmark.py")], cwd=wt).returncode
        if rc != 0:
            return rc
        diffs = {}
        for f in sorted((ROOT / "reports/tables/v23_regression").glob("*.csv")):
            g = wt / "reports/tables/v23_regression" / f.name
            if g.exists():
                a, b = pd.read_csv(f), pd.read_csv(g)
                num = [c for c in a.select_dtypes("number").columns if "runtime" not in c and "second" not in c]
                diffs[f.name] = float((a[num] - b[num]).abs().max().max()) if a.shape == b.shape else "shape differs"
        print("frozen-tag benchmark vs committed tables (timing columns excluded):", diffs)
    finally:
        subprocess.run(["git", "worktree", "remove", "--force", str(wt)], cwd=ROOT)
    sys.path.insert(0, str(ROOT))
    from pramana.serialization import load_model
    pr = load_model(ROOT / "models" / "pramana_v23.joblib")
    R = pd.read_csv(ROOT / "reports/tables/v23_regression/cases_model_predictions.csv.gz")
    P = pd.read_csv(ROOT / "reports/tables/v22_final/cases_pred.csv.gz", low_memory=False)
    same_pred = bool((pr.engine_v23.score_table(P)["decision"].to_numpy() ==
                      R[R.candidate == "v2.3 (frozen engine)"]["decision"].to_numpy()).all())
    same_claims = all(bool((pr.engine_v23.score_table(t)["decision"].to_numpy() == t["v22_decision"].to_numpy()).all())
                      for t in (pd.read_csv(ROOT / f"reports/tables/v22_final/cases_{k}.csv.gz", low_memory=False)
                                for k in ("claims", "errors", "nohist")))
    print("current engine: prediction decisions identical to frozen", same_pred, "| claim decisions identical to v2.2", same_claims)
    ok = all(isinstance(v, float) and v < 1e-9 for v in diffs.values()) and same_pred and same_claims
    return 0 if ok else 1


def check_v23_freeze() -> int:
    """Refit with scripts/34 into the working tree, compare thresholds/coefficients and decisions, restore the frozen files."""
    import shutil
    keep = ["FREEZE_v23.json", "models/pramana_v23.joblib", "models/pramana_v23.joblib.env.json", "models/engine_v23.yaml"]
    bak = ROOT / ".freeze23_backup"
    bak.mkdir(exist_ok=True)
    for f in keep:
        shutil.copy2(ROOT / f, bak / Path(f).name)
    rc = subprocess.run([sys.executable, str(ROOT / "scripts" / "34_v23_freeze.py")], cwd=ROOT).returncode
    same_yaml = (ROOT / "models/engine_v23.yaml").read_bytes() == (bak / "engine_v23.yaml").read_bytes()
    for f in keep:
        shutil.copy2(bak / Path(f).name, ROOT / f)
    shutil.rmtree(bak)
    print("refit engine_v23.yaml identical to the frozen configuration:", same_yaml)
    return rc or (0 if same_yaml else 1)


def check_v22_freeze() -> int:
    """Refit with scripts/25_v22_freeze.py, compare the model hash with FREEZE_v22.json, then restore the frozen files."""
    import hashlib
    import shutil
    keep = ["FREEZE_v22.json", "models/pramana_v22.joblib", "models/pramana_v22.joblib.env.json", "models/engine_v22.yaml"]
    bak = ROOT / ".freeze_backup"
    bak.mkdir(exist_ok=True)
    for f in keep:
        shutil.copy2(ROOT / f, bak / Path(f).name)
    frozen = json.loads((ROOT / "FREEZE_v22.json").read_text())["sha256"]
    rc = subprocess.run([sys.executable, str(ROOT / "scripts" / "25_v22_freeze.py")], cwd=ROOT).returncode
    yaml_same = hashlib.sha256((ROOT / "models/engine_v22.yaml").read_bytes()).hexdigest() == frozen["models/engine_v22.yaml"]
    shutil.copy2(ROOT / "models/pramana_v22.joblib", bak / "refit.joblib")
    shutil.copy2(ROOT / "models/pramana_v22.joblib.env.json", bak / "refit.joblib.env.json")
    for f in keep:
        shutil.copy2(bak / Path(f).name, ROOT / f)
    # pickle bytes are not reproducible across processes (string-hash randomisation orders pickled sets), so the
    # refit is compared by behaviour: predictions, intervals, risk and decisions on every development record
    sys.path.insert(0, str(ROOT))
    import numpy as np
    import pandas as pd
    from pramana.serialization import load_model
    a, b = load_model(ROOT / "models/pramana_v22.joblib"), load_model(bak / "refit.joblib")
    d = pd.read_csv(ROOT / "data/processed/panel_v22_dev_1997_2017.csv.gz")
    d = d[d.year >= 2012]
    ca, cb = a.candidates(d), b.candidates(d)
    ta, tb = a.agent_table(d, cand=ca), b.agent_table(d, cand=cb)
    sa, sb = a.engine_v22.score_table(ta), b.engine_v22.score_table(tb)
    maxdiff = max(float(np.nanmax(np.abs(ca[c].to_numpy(float) - cb[c].to_numpy(float)))) for c in ("y_pred", "y_lo", "y_hi"))
    rdiff = float(np.max(np.abs(sa["risk"] - sb["risk"])))
    same_dec = bool((sa["decision"] == sb["decision"]).all())
    shutil.rmtree(bak)
    print(f"refit vs frozen on {len(d)} records: max |prediction/interval diff| {maxdiff:.2e}, max |risk diff| {rdiff:.2e}, "
          f"identical decisions {same_dec}, engine_v22.yaml identical {yaml_same}")
    return rc or (0 if (maxdiff < 1e-9 and rdiff < 1e-9 and same_dec and yaml_same) else 1)


# Frozen artifacts that a full pipeline run regenerates with different BYTES but equal content: gzip stores a
# timestamp, and pickle bytes depend on Python's per-process string-hash seed. Before the final test they are restored
# from git, after checking that the regenerated content is equal. Code and configuration are never restored.
REGENERATED_FROZEN = {"data/processed/panel_v22_dev_1997_2017.csv.gz": "csv",
                      "models/pramana_v2.joblib": "v2.1 model (p-tables already compared by the pipeline)",
                      "models/pramana_v2.joblib.env.json": "sidecar of the v2.1 model"}


def restore_regenerated_frozen() -> bool:
    import hashlib
    import io
    import pandas as pd
    frozen = json.loads((ROOT / "FREEZE_v22.json").read_text())["sha256"]
    for f, h in frozen.items():
        if hashlib.sha256((ROOT / f).read_bytes()).hexdigest() == h:
            continue
        if f not in REGENERATED_FROZEN:
            print(f"frozen file changed and not restorable: {f}")
            return False
        committed = subprocess.run(["git", "show", f"v2.2-freeze:{f}"], cwd=ROOT, capture_output=True).stdout
        if REGENERATED_FROZEN[f] == "csv":
            new, old = pd.read_csv(ROOT / f, low_memory=False), pd.read_csv(io.BytesIO(committed), compression="gzip", low_memory=False)
            if not (new.shape == old.shape and new.equals(old)):
                print(f"regenerated {f} differs in content from the frozen version")
                return False
        (ROOT / f).write_bytes(committed)
        print(f"restored frozen {f} ({REGENERATED_FROZEN[f]}; regenerated bytes differ)")
    return True


def check_v22_final() -> int:
    """On branches after v2.2 (shared files changed by v2.3), the v2.2 final test is re-run from its own tag in a
    temporary git worktree and compared with the committed v2.2 results."""
    import hashlib
    frozen = json.loads((ROOT / "FREEZE_v22.json").read_text())["sha256"]
    code_changed = [f for f, h in frozen.items() if f not in REGENERATED_FROZEN and
                    hashlib.sha256((ROOT / f).read_bytes()).hexdigest() != h]
    if code_changed:
        return check_v22_final_in_worktree(code_changed)
    return _check_v22_final_here()


def check_v22_final_in_worktree(changed) -> int:
    import shutil
    import tempfile
    import pandas as pd
    print("frozen v2.2 files changed on this branch (" + ", ".join(changed) + "): re-running from tag v2.2-final-test")
    wt = Path(tempfile.mkdtemp(prefix="pramana_v22_"))
    subprocess.run(["git", "worktree", "add", "--detach", str(wt), "v2.2-final-test"], cwd=ROOT, check=True)
    try:
        raw = "data/external/raw/crop-wise-area-production-yield.csv"
        shutil.copy2(ROOT / raw, wt / raw)
        rc = subprocess.run([sys.executable, str(wt / "scripts" / "26_v22_final_test.py")], cwd=wt).returncode
        if rc != 0:
            print("final test did not run - no comparison made")
            return rc
        diffs = {}
        for f in sorted((ROOT / "reports/tables/v22_final").glob("*.csv")):
            if not (wt / "reports/tables/v22_final" / f.name).exists():
                continue
            a, b = pd.read_csv(f), pd.read_csv(wt / "reports/tables/v22_final" / f.name)
            num = a.select_dtypes("number").columns
            diffs[f.name] = float((a[num] - b[num]).abs().max().max()) if a.shape == b.shape else "shape differs"
        print("max abs difference to committed final results:", diffs)
        return 0 if all(isinstance(v, float) and v < 1e-9 for v in diffs.values()) else 1
    finally:
        subprocess.run(["git", "worktree", "remove", "--force", str(wt)], cwd=ROOT)


def _check_v22_final_here() -> int:
    import shutil
    if not restore_regenerated_frozen():
        return 1
    ref = ROOT / "reports" / "tables" / "v22_final"
    tmp = ROOT / "reports" / "tables" / "_v22_final_committed"
    shutil.copytree(ref, tmp, dirs_exist_ok=True)
    rc = subprocess.run([sys.executable, str(ROOT / "scripts" / "26_v22_final_test.py")], cwd=ROOT).returncode
    if rc != 0:
        shutil.copytree(tmp, ref, dirs_exist_ok=True)
        shutil.rmtree(tmp)
        print("final test did not run - no comparison made")
        return rc
    import pandas as pd
    diffs = {}
    for f in sorted(tmp.glob("*.csv")):
        a, b = pd.read_csv(f), pd.read_csv(ref / f.name)
        num = a.select_dtypes("number").columns
        diffs[f.name] = float((a[num] - b[num]).abs().max().max()) if a.shape == b.shape else "shape differs"
    shutil.rmtree(tmp)
    print("max abs difference to committed final results:", diffs)
    return rc or (0 if all(isinstance(v, float) and v < 1e-9 for v in diffs.values()) else 1)


def verify_benchmark() -> int:
    import hashlib
    info = json.loads((ROOT / "data" / "benchmark" / "FROZEN.json").read_text())
    sha = hashlib.sha256((ROOT / "data" / "benchmark" / "independent_benchmark.csv").read_bytes()).hexdigest()
    print("benchmark SHA-256", "matches FROZEN.json" if sha == info["sha256"] else "DIFFERS from FROZEN.json")
    return 0 if sha == info["sha256"] else 1


def run(stage):
    sid, cmd, label = stage
    print(f"\n=== {sid}  {label} ===", flush=True)
    t = time.time()
    if cmd[0] == "verify_benchmark":
        rc = verify_benchmark()
    elif cmd[0] == "check_v22_freeze":
        rc = check_v22_freeze()
    elif cmd[0] == "check_v22_final":
        rc = check_v22_final()
    elif cmd[0] == "check_v23_freeze":
        rc = check_v23_freeze()
    elif cmd[0] == "check_v23_benchmark":
        rc = check_v23_benchmark()
    elif sid == "12a" and (ROOT / "data" / "external" / "idp_apy_8crops_1997_2017.csv").exists():
        print("extract present - skipped"); rc = 0
    else:
        rc = subprocess.run([sys.executable, str(ROOT / "scripts" / cmd[0]), *cmd[1:]], cwd=ROOT).returncode
    if rc != 0:
        sys.exit(f"\nstage {sid} failed (exit code {rc}) - fix the error above and re-run with --from {sid}")
    dt = round(time.time() - t, 1)
    print(f"--- done in {dt:.0f} s", flush=True)
    return {"step": sid, "script": " ".join(cmd), "seconds": dt}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="start", default=None)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--strict-env", action="store_true", help="stop if installed packages differ from requirements-lock.txt")
    a = ap.parse_args()
    sys.path.insert(0, str(ROOT))
    from pramana.serialization import check_installed_against_lock
    diffs = check_installed_against_lock(ROOT / "requirements-lock.txt")
    if diffs:
        print("WARNING: environment differs from requirements-lock.txt (results may differ from reports/):")
        for d in diffs:
            print("   ", d)
        if a.strict_env:
            sys.exit(2)
    ids = [s[0] for s in STAGES]
    if a.smoke:
        todo = [s for s in STAGES if s[0] in ("00", "02", "08")]       # quick: checksums, dataset, benchmark hash
    elif a.only:
        todo = [s for s in STAGES if s[0] in a.only]
    elif a.start:
        todo = STAGES[ids.index(a.start):]
    else:
        todo = STAGES
    t0 = time.time()
    timing = [run(s) for s in todo]
    if a.smoke:
        rc = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "tests/test_engine_v2.py", "tests/test_leakage_v2.py", "tests/test_serialization.py"], cwd=ROOT).returncode
        sys.exit(rc)
    total = round(time.time() - t0, 1)
    print(f"\nFinished {len(todo)} stage(s) in {total / 60:.1f} min.")
    if not a.start and not a.only:
        import platform
        import pandas as pd
        timing.append({"step": "total", "script": "", "seconds": total})
        pd.DataFrame(timing).assign(python=platform.python_version()).to_csv(ROOT / "reports" / "tables" / "run_all_timing.csv", index=False)
        sys.path.insert(0, str(ROOT))
        from pramana.evaluation.summary import write_all
        write_all()


if __name__ == "__main__":
    main()

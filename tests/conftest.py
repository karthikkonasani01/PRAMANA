import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
import os, tempfile  # noqa: E402
os.environ.setdefault("PRAMANA_RUNS_DIR", tempfile.mkdtemp(prefix="pramana_runs_"))   # tests never touch runs/
sys.path.insert(0, str(ROOT))

from pramana import config as C  # noqa: E402


@pytest.fixture(scope="session")
def data() -> pd.DataFrame:
    if not C.INTEGRATED.exists():
        pytest.skip("data/processed/pramana_state_dataset.csv is missing - run `python run_all.py` first")
    return pd.read_csv(C.INTEGRATED)


@pytest.fixture(scope="session")
def pr():
    from pramana.pipeline import Pramana
    path = C.MODELS_DIR / "pramana.joblib"
    if not path.exists():
        pytest.skip("models/pramana.joblib is missing - run `python run_all.py` first")
    return Pramana.load(path)


@pytest.fixture(scope="session")
def pr2():
    from pramana.pipeline import Pramana
    path = C.MODELS_DIR / "pramana_v2.joblib"
    if not path.exists():
        pytest.skip("models/pramana_v2.joblib is missing - run `python run_all.py` first")
    return Pramana.load(path)


def flags_of(result: dict) -> set:
    return {f for a in result["agents"].values() for f in a["flags"]}


def severities_of(result: dict, agent: str) -> set:
    return {e["severity"] for e in result["agents"][agent]["evidence"]}

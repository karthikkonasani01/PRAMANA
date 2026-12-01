"""Version-checked model persistence (v2.2).

Why: joblib/pickle files are only safe to load with the library versions that wrote them. A model written with
pandas 3 stores ``StringDtype`` objects whose constructor changed; loading it under pandas 2.x fails with
``TypeError: StringDtype.__init__() takes from 1 to 2 positional arguments but 3 were given`` (reproduced in
reports/v22/serialization_check.txt). Worse, a scikit-learn version mismatch can load *without* an error and
predict differently.

What this module does
* ``save_model`` converts pandas string columns / indexes to plain ``object`` dtype (portable across pandas 2 and
  3), pickles with joblib and writes ``<file>.env.json``: Python, numpy, pandas, scikit-learn and joblib versions
  and the file's SHA-256.
* ``load_model`` refuses to load when the sidecar is missing, the checksum differs, or a library's compatibility
  version differs (Python major.minor, numpy major, pandas major, scikit-learn major.minor, joblib major), with a
  message that says exactly which versions differ and how to fix it. Setting the environment variable
  ``PRAMANA_ALLOW_ENV_MISMATCH=1`` downgrades the version check (never the checksum) to a warning.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

# library -> number of version components that must match
COMPAT = {"python": 2, "numpy": 1, "pandas": 1, "scikit-learn": 2, "joblib": 1}


class ModelEnvironmentError(RuntimeError):
    """A model file cannot be loaded safely in the current Python environment."""


def environment() -> dict:
    import sklearn
    return {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__, "joblib": joblib.__version__}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_string_dtype(dt) -> bool:
    return isinstance(dt, pd.StringDtype) or (getattr(dt, "name", "") in ("str", "string"))


def _portable_frame(x):
    if isinstance(x, pd.DataFrame):
        cols = [c for c in x.columns if _is_string_dtype(x[c].dtype)]
        if cols:
            x[cols] = x[cols].astype(object)
        if _is_string_dtype(x.columns.dtype):
            x.columns = pd.Index(list(x.columns), dtype=object)
        x.index = _portable_index(x.index)
    elif isinstance(x, pd.Series):
        x.index = _portable_index(x.index)
        if _is_string_dtype(x.dtype):
            return x.astype(object)
    elif isinstance(x, pd.Index):
        return _portable_index(x)
    return x


def _portable_index(ix: pd.Index) -> pd.Index:
    if isinstance(ix, pd.MultiIndex):
        return pd.MultiIndex.from_arrays([_portable_index(ix.get_level_values(i)) for i in range(ix.nlevels)],
                                         names=ix.names)
    if _is_string_dtype(ix.dtype):
        return pd.Index(ix.to_numpy(dtype=object), dtype=object, name=ix.name)
    return ix


def make_portable(obj, _seen=None, _depth=0):
    """Recursively replace pandas string dtypes by object dtype inside obj (in place where possible)."""
    if _seen is None:
        _seen = set()
    if id(obj) in _seen or _depth > 8:
        return obj
    _seen.add(id(obj))
    if isinstance(obj, (pd.DataFrame, pd.Series, pd.Index)):
        return _portable_frame(obj)
    if isinstance(obj, dict):
        for k in list(obj):
            obj[k] = make_portable(obj[k], _seen, _depth + 1)
        return obj
    if isinstance(obj, list):
        for i, v in enumerate(obj):
            obj[i] = make_portable(v, _seen, _depth + 1)
        return obj
    if isinstance(obj, tuple):
        return type(obj)(make_portable(v, _seen, _depth + 1) for v in obj) if not hasattr(obj, "_fields") else obj
    if hasattr(obj, "__dict__") and not isinstance(obj, type) and type(obj).__module__.split(".")[0] in ("pramana", "sklearn", "__main__"):
        for k, v in list(vars(obj).items()):
            try:
                setattr(obj, k, make_portable(v, _seen, _depth + 1))
            except AttributeError:
                pass
    return obj


def sidecar(path) -> Path:
    path = Path(path)
    return path.with_name(path.name + ".env.json")


def save_model(obj, path) -> dict:
    path = Path(path)
    make_portable(obj)
    joblib.dump(obj, path)
    meta = {"file": path.name, "sha256": _sha256(path), "environment": environment(),
            "platform": f"{platform.system()} {platform.machine()}", "pramana_model_format": 2}
    sidecar(path).write_text(json.dumps(meta, indent=1))
    return meta


def check_environment(meta: dict, current: dict | None = None) -> list[str]:
    current = current or environment()
    bad = []
    for lib, k in COMPAT.items():
        want, have = meta["environment"].get(lib), current.get(lib)
        if want is None or have is None:
            continue
        if want.split(".")[:k] != have.split(".")[:k]:
            bad.append(f"{lib}: model written with {want}, this environment has {have}")
    return bad


def load_model(path, allow_mismatch: bool | None = None):
    path = Path(path)
    if allow_mismatch is None:
        allow_mismatch = os.environ.get("PRAMANA_ALLOW_ENV_MISMATCH", "") == "1"
    if not path.exists():
        raise ModelEnvironmentError(f"{path} not found - run `python run_all.py` first.")
    sc = sidecar(path)
    if not sc.exists():
        raise ModelEnvironmentError(f"{path.name} has no {sc.name} (library versions + checksum). It was not written by "
                                    "pramana.serialization.save_model; rebuild it with `python run_all.py`.")
    meta = json.loads(sc.read_text())
    if _sha256(path) != meta["sha256"]:
        raise ModelEnvironmentError(f"{path.name}: SHA-256 does not match {sc.name}; the file was changed or corrupted.")
    bad = check_environment(meta)
    if bad:
        msg = (f"{path.name} was saved in a different environment:\n  " + "\n  ".join(bad) +
               "\nInstall the locked versions (pip install -r requirements-lock.txt, Python 3.11) or rebuild the models "
               "in this environment (python run_all.py).")
        if not allow_mismatch:
            raise ModelEnvironmentError(msg)
        warnings.warn(msg + "\nPRAMANA_ALLOW_ENV_MISMATCH=1 is set: loading anyway; results may differ.")
    try:
        return joblib.load(path)
    except Exception as e:  # noqa: BLE001
        raise ModelEnvironmentError(f"{path.name} could not be unpickled in this environment ({type(e).__name__}: {e}). "
                                    "Install requirements-lock.txt or rebuild with `python run_all.py`.") from e


def check_installed_against_lock(lock_file) -> list[str]:
    """Compare installed distributions with requirements-lock.txt (exact pins). Returns human-readable differences."""
    from importlib.metadata import PackageNotFoundError, version
    out = []
    for line in Path(lock_file).read_text().splitlines():
        line = line.split("#")[0].strip()
        if "==" not in line:
            continue
        name, want = line.split("==")
        try:
            have = version(name)
        except PackageNotFoundError:
            out.append(f"{name}: not installed (locked {want})")
            continue
        if have != want:
            out.append(f"{name}: installed {have}, locked {want}")
    if sys.version_info[:2] != (3, 11):
        out.append(f"python: running {platform.python_version()}, results were produced with 3.11.9")
    return out

"""v2.2: model files are portable and never loaded silently in an incompatible environment."""
import json
import pickletools

import numpy as np
import pandas as pd
import pytest

from pramana import config as C
from pramana.serialization import (ModelEnvironmentError, check_environment, environment, load_model, make_portable,
                                   save_model, sidecar)

MODELS = sorted(p for p in C.MODELS_DIR.glob("*.joblib"))


@pytest.mark.parametrize("path", MODELS, ids=lambda p: p.name)
def test_every_model_has_env_sidecar_and_checksum(path):
    meta = json.loads(sidecar(path).read_text())
    assert set(meta["environment"]) >= {"python", "numpy", "pandas", "scikit-learn", "joblib"}
    assert len(meta["sha256"]) == 64


@pytest.mark.parametrize("path", MODELS, ids=lambda p: p.name)
def test_no_pandas_string_dtype_pickled(path):
    import joblib
    obj = joblib.load(path)
    import pickle
    ops = {str(arg) for _, arg, _ in pickletools.genops(pickle.dumps(obj)) if isinstance(arg, str)}
    assert "StringDtype" not in ops and "ArrowStringArray" not in ops


def test_roundtrip_and_portable(tmp_path):
    df = pd.DataFrame({"crop": pd.array(["Rice", "Wheat"], dtype="string"), "y": [1.0, 2.0]}).set_index("crop")
    obj = {"frame": df}
    save_model(obj, tmp_path / "m.joblib")
    back = load_model(tmp_path / "m.joblib")
    assert back["frame"].index.dtype == object
    assert np.allclose(back["frame"]["y"], [1, 2])


def test_refuses_missing_sidecar(tmp_path):
    import joblib
    joblib.dump({"a": 1}, tmp_path / "x.joblib")
    with pytest.raises(ModelEnvironmentError, match="env.json"):
        load_model(tmp_path / "x.joblib")


def test_refuses_tampered_file(tmp_path):
    save_model({"a": 1}, tmp_path / "x.joblib")
    with open(tmp_path / "x.joblib", "ab") as f:
        f.write(b"0")
    with pytest.raises(ModelEnvironmentError, match="SHA-256"):
        load_model(tmp_path / "x.joblib")


def test_refuses_version_mismatch_unless_overridden(tmp_path):
    p = tmp_path / "x.joblib"
    save_model({"a": 1}, p)
    meta = json.loads(sidecar(p).read_text())
    meta["environment"]["pandas"] = "2.2.3"
    sidecar(p).write_text(json.dumps(meta))
    with pytest.raises(ModelEnvironmentError, match="pandas: model written with 2.2.3"):
        load_model(p, allow_mismatch=False)
    with pytest.warns(UserWarning):
        assert load_model(p, allow_mismatch=True) == {"a": 1}


def test_patch_versions_are_compatible():
    cur = environment()
    meta = {"environment": dict(cur)}
    meta["environment"]["numpy"] = cur["numpy"].split(".")[0] + ".0.0"
    assert check_environment(meta, cur) == []


def test_make_portable_handles_multiindex():
    ix = pd.MultiIndex.from_arrays([pd.array(["a"], dtype="string"), [1]])
    s = make_portable(pd.Series([1.0], index=ix))
    assert s.index.get_level_values(0).dtype == object

"""Check that the installed packages match requirements-lock.txt and that every model can be loaded safely.

    python scripts/check_environment.py          # exit code 0 = OK, 1 = problems found
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pramana.serialization import ModelEnvironmentError, check_installed_against_lock, environment, load_model  # noqa: E402


def main() -> int:
    print("Environment:", environment())
    bad = check_installed_against_lock(ROOT / "requirements-lock.txt")
    print("Packages vs requirements-lock.txt:", "OK" if not bad else "")
    for b in bad:
        print("  DIFFERENT", b)
    models_ok = True
    for p in sorted((ROOT / "models").glob("*.joblib")):
        try:
            load_model(p, allow_mismatch=False)
            print("  model OK      ", p.name)
        except ModelEnvironmentError as e:
            models_ok = False
            print("  model REFUSED ", p.name, "-", str(e).splitlines()[0])
    return 0 if (models_ok and not bad) else 1


if __name__ == "__main__":
    sys.exit(main())

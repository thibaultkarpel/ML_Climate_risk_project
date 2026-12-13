"""First cell of analysis.ipynb: make the pinned packages importable, whatever kernel runs the notebook.

If the kernel already has the versions of requirements.txt, nothing is done. Otherwise they are installed once in
.packages/ inside the project and placed first on sys.path: the user's own environment is never modified."""
import ctypes
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOCAL = ROOT / ".packages" / f"py{sys.version_info.major}{sys.version_info.minor}"


def _pins():
    lines = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    return [ln.strip() for ln in lines if "==" in ln and not ln.startswith("#")]


def _installed(pin):
    name, wanted = pin.split("==")
    try:
        return version(name) == wanted
    except PackageNotFoundError:
        return False


def _load_openmp():
    """Mac only. XGBoost expects Homebrew's OpenMP library and fails to import without it. scikit-learn ships the same
    library under another internal name: load a copy carrying the name XGBoost asks for."""
    xgb = Path(find_spec("xgboost").origin).parent / "lib" / "libxgboost.dylib"
    try:
        ctypes.CDLL(str(xgb))
        return
    except OSError:
        pass
    source = Path(find_spec("sklearn").origin).parent / ".dylibs" / "libomp.dylib"
    old, new = b"/DLC/sklearn/.dylibs/libomp.dylib", b"@rpath/libomp.dylib"
    copy = LOCAL / "openmp" / "libomp.dylib"
    try:
        copy.parent.mkdir(parents=True, exist_ok=True)
        copy.write_bytes(source.read_bytes().replace(old, new.ljust(len(old), b"\0")))
        subprocess.run(["codesign", "--force", "--sign", "-", str(copy)], check=True, capture_output=True)
        ctypes.CDLL(str(copy), ctypes.RTLD_GLOBAL)
        ctypes.CDLL(str(xgb))
    except (OSError, subprocess.CalledProcessError) as e:
        raise RuntimeError("XGBoost needs the OpenMP library: run `brew install libomp`, then restart the kernel.") from e


def prepare():
    if sys.version_info < (3, 12):
        raise RuntimeError(f"This notebook needs Python 3.12 or later; the selected kernel runs {sys.version.split()[0]}. "
                           "Select another kernel (https://www.python.org/downloads/) and run again.")
    pins = _pins()
    if not all(map(_installed, pins)):
        done = LOCAL / "installed.txt"
        if not done.exists() or done.read_text(encoding="utf-8") != "\n".join(pins):
            print("First run: installing the packages in .packages/ (a few minutes)...", flush=True)
            r = subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--disable-pip-version-check",
                                "--upgrade", "--target", str(LOCAL), *pins], capture_output=True, text=True)
            if r.returncode:
                raise RuntimeError("Package installation failed (is there an internet connection?):\n" + r.stderr[-2000:])
            done.write_text("\n".join(pins), encoding="utf-8")
        sys.path.insert(0, str(LOCAL))
    if sys.platform == "darwin":
        _load_openmp()
    print("Environment ready.")

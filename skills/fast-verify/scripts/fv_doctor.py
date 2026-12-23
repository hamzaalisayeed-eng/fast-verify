#!/usr/bin/env python3
"""Check that fast-verify can work here: interpreter, cores, optional libraries, cache, workers."""
import importlib.util
import os
import subprocess
import sys
import sysconfig
import tempfile
from importlib import metadata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fv_core as core  # noqa: E402

OPTIONAL = {"numpy": "arrays, vectorised checks", "numba": "compiles loops that depend on the previous step",
            "pandas": "tables", "polars": "fast multi-threaded tables", "joblib": "alternative parallel runner"}


def main():
    core.utf8_console()
    ok = sys.version_info >= (3, 9)
    print("%s python %s (%s)" % ("ok  " if ok else "FAIL", sys.version.split()[0], sys.executable))
    if not ok:
        print("     fast-verify needs Python 3.9 or newer")
        return 1
    free = bool(sysconfig.get_config_var("Py_GIL_DISABLED"))
    gil = getattr(sys, "_is_gil_enabled", lambda: True)()
    print("ok   %s logical CPUs; %s" % (os.cpu_count(), "free-threaded build, GIL %s" % ("on" if gil else "off") if free else "standard GIL build"))
    for name, use in OPTIONAL.items():
        if importlib.util.find_spec(name):
            try:
                version = metadata.version(name)
            except metadata.PackageNotFoundError:
                version = "?"
            print("ok   %s %s" % (name, version))
        else:
            print("--   %s not installed (optional: %s)" % (name, use))
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) if sys.version_info >= (3, 10) else tempfile.TemporaryDirectory() as tmp:
        with open(os.path.join(tmp, "fv_selftest.py"), "w", encoding="utf-8") as f:
            f.write("def check(p):\n    print('noise')\n    return {'sq': p['x'] ** 2}\n")
        cmd = [sys.executable, os.path.join(core.SCRIPT_DIR, "fv_sweep.py"), "run", "--func", "fv_selftest.py:check",
               "--grid", '{"x": [1, 2, 3, 4]}', "--workers", "2", "--require-full"]
        for label, expect in (("workers and cache write", "4 executed, 0 from cache"), ("cache reuse", "0 executed, 4 from cache")):
            try:
                r = subprocess.run(cmd, cwd=tmp, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=90)
                good, detail = r.returncode == 0 and expect in r.stdout, (r.stdout + r.stderr).strip()
            except subprocess.TimeoutExpired:
                good, detail = False, "timed out; security software may be scanning new processes"
            print("%s %s" % ("ok  " if good else "FAIL", label))
            if not good:
                print("     " + detail[-600:].replace("\n", "\n     "))
                return 1
    if os.environ.get("PYTHONPATH"):
        print("note PYTHONPATH is set; modules found there are hashed as project code")
    return 0


if __name__ == "__main__":
    sys.exit(main())

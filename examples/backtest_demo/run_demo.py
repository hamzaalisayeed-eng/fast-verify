"""Before/after on a 72-strategy backtest, with proof that the answers match. Needs numpy; about a minute.

  python run_demo.py [workers]
"""
import os
import re
import subprocess
import sys
import tempfile
import time

import cases

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(HERE, "..", "..", "skills", "fast-verify", "scripts")
WORKERS = sys.argv[1] if len(sys.argv) > 1 else "3"


def run(label, *cmd, expect=0):
    start = time.perf_counter()
    r = subprocess.run([sys.executable, *cmd], cwd=HERE, capture_output=True, text=True, encoding="utf-8", errors="replace")
    took = time.perf_counter() - start
    if r.returncode != expect:
        sys.exit("%s: exit %s, expected %s\n%s%s" % (label, r.returncode, expect, r.stdout, r.stderr))
    return took, r.stdout


def main():
    cases.make_prices()
    sweep, compare = os.path.join(SCRIPTS, "fv_sweep.py"), os.path.join(SCRIPTS, "fv_compare.py")
    with tempfile.TemporaryDirectory() as tmp:
        def go(label, func, workers, *extra):
            out = os.path.join(tmp, "one" if workers == "1" else "many")
            return run(label, sweep, "run", "--func", func, "--params-func", "cases.py:grid", "--data", "prices.npy",
                       "--workers", workers, "--out", out, "--name", "demo", "--require-full", *extra)
        before = os.path.join(tmp, "before.jsonl")
        base, _ = run("baseline", "baseline.py", before)
        rows = [("original script", base)]
        rows.append(("original check, sweep runner, %s workers" % WORKERS, go("slow sweep", "slow.py:evaluate", WORKERS)[0]))
        rows.append(("rewritten check, 1 worker", go("fast 1", "fast.py:evaluate", "1", "--setup", "fast.py:load")[0]))
        rows.append(("rewritten check, %s workers" % WORKERS, go("fast n", "fast.py:evaluate", WORKERS, "--setup", "fast.py:load")[0]))
        took, text = go("cached", "fast.py:evaluate", WORKERS, "--setup", "fast.py:load")
        rows.append(("same again, from cache", took))
        assert "0 executed, 72 from cache" in text, text
        after = os.path.join(tmp, "many", "runs", "demo", "results.jsonl")
        _, proof = run("compare", compare, "files", before, after, "--key", "params", "--ignore", "i,status,stage")
        _, bug = run("lookahead", compare, "funcs", "--slow", "fast.py:evaluate_standalone", "--fast", "fast.py:evaluate_lookahead",
                     "--cases-func", "cases.py:grid", expect=1)
    for label, seconds in rows:
        print("%-46s %7.2fs  %6.1fx" % (label, seconds, base / seconds))
    print("\nrewritten vs original, all 72 parameter sets, tolerance 1e-9:\n  " + proof.strip().replace("\n", "\n  "))
    print("\nplanted lookahead bug:\n  %s, %s" % (bug.splitlines()[0], re.search(r"compared.*", bug).group(0)))


if __name__ == "__main__":
    main()

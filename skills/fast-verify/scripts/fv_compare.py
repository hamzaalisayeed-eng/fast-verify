#!/usr/bin/env python3
"""Prove that a fast version gives the same answer as the slow one.

  python fv_compare.py funcs --slow old.py:check --fast new.py:check --cases cases.json
  python fv_compare.py files before.json after.json       (.json .jsonl .csv .npy .npz)

Exit 0 = equivalent, 1 = different, 2 = could not compare. A comparison that checked no values, or
only constant ones, never counts as proof. Standard library only; numpy is used if the data needs it.
"""
import argparse
import copy
import csv
import json
import math
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fv_core as core  # noqa: E402
from fv_core import ConfigError  # noqa: E402


class Comparer:
    def __init__(self, rtol, atol, tols=None, ignore=()):
        self.rtol, self.atol, self.tols, self.ignore = rtol, atol, tols or {}, set(ignore)
        self.values = self.mismatches = self.nans = 0
        self.max_abs = self.max_rel = 0.0
        self.examples, self.seen, self.notes = [], set(), set()

    def fail(self, path, text, n=1):
        self.mismatches += n
        self.examples.append("%s: %s" % (path or "(root)", text))

    def _see(self, value):
        self.values += 1
        if len(self.seen) < 3:
            self.seen.add(repr(value))

    def number(self, a, b, path, field):
        self._see(a)
        if isinstance(a, int) and isinstance(b, int):
            if a != b:
                self.fail(path, "%r != %r" % (a, b))
                self._track(abs(a - b), max(abs(a), abs(b)))
            return
        if math.isnan(a) and math.isnan(b):
            self.nans += 1
            return
        if a == b:
            return
        rtol, atol = self.tols.get(field, (self.rtol, self.atol))
        if not math.isfinite(a) or not math.isfinite(b):
            self.fail(path, "%r != %r" % (a, b))
            return
        diff, size = abs(a - b), max(abs(a), abs(b))
        self._track(diff, size)
        if diff > max(atol, rtol * size):
            self.fail(path, "%r != %r (diff %.3g)" % (a, b, diff))

    def _track(self, diff, size):
        self.max_abs = max(self.max_abs, diff)
        self.max_rel = max(self.max_rel, diff / size if size else 0.0)

    def arrays(self, a, b, path, field):
        import numpy as np
        if a.shape != b.shape:
            return self.fail(path, "shape %s != %s" % (a.shape, b.shape))
        if a.dtype != b.dtype:
            self.notes.add("dtype differs at %s: %s vs %s" % (path or "(root)", a.dtype, b.dtype))
        if a.dtype.names or a.dtype.kind not in "fiub" or b.dtype.kind not in "fiub":
            return self.compare(a.tolist(), b.tolist(), path, field)
        self.values += a.size
        for v in np.unique(a[:: max(1, len(a) // 1000)] if a.ndim else a)[:3].tolist():
            self.seen.add(repr(v))
        if a.dtype.kind in "iub" and b.dtype.kind in "iub":
            bad = a != b
        else:
            rtol, atol = self.tols.get(field, (self.rtol, self.atol))
            both_nan = np.isnan(a) & np.isnan(b)
            self.nans += int(both_nan.sum())
            with np.errstate(all="ignore"):
                diff, size = np.abs(a - b), np.maximum(np.abs(a), np.abs(b))
                same = both_nan | (a == b)
                bad = ~same & ~(np.isfinite(diff) & (diff <= np.maximum(atol, rtol * size)))
                real = ~same & np.isfinite(diff)
                if real.any():
                    self.max_abs = max(self.max_abs, float(diff[real].max()))
                    self.max_rel = max(self.max_rel, float((diff[real] / size[real]).max()))
        if bad.any():
            at = np.argwhere(np.atleast_1d(bad))
            first = tuple(int(x) for x in at[0])
            self.fail("%s%s" % (path, list(first)), "%r != %r (first of %d in this array)"
                      % (np.atleast_1d(a)[first].item(), np.atleast_1d(b)[first].item(), len(at)), len(at))

    def compare(self, a, b, path="", field=None):
        if field in self.ignore:
            return
        a, b = simplify(a), simplify(b)
        if is_array(a) or is_array(b):
            import numpy as np
            try:
                return self.arrays(np.asarray(a), np.asarray(b), path, field)
            except ValueError:
                return self.fail(path, "one side is not a regular array")
        if isinstance(a, dict) and isinstance(b, dict):
            for key in list(a) + [k for k in b if k not in a]:
                if key in self.ignore:
                    continue
                where = "%s.%s" % (path, key) if path else str(key)
                if key not in b or key not in a:
                    self.fail(where, "missing from the %s" % ("fast/second side" if key not in b else "slow/first side"))
                else:
                    self.compare(a[key], b[key], where, key)
        elif isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
            if len(a) != len(b):
                self.fail(path, "length %d != %d" % (len(a), len(b)))
            for i, (x, y) in enumerate(zip(a, b)):
                self.compare(x, y, "%s[%d]" % (path, i), field)
        elif isinstance(a, bool) or isinstance(b, bool):
            self._see(a)
            if a is not b:
                self.fail(path, "%r != %r" % (a, b))
        elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
            self.number(a, b, path, field)
        else:
            self._see(a)
            if type(a) is not type(b) or a != b:
                self.fail(path, "%.80r != %.80r" % (a, b))

    def verdict(self, limit=8):
        lines = ["compared %d values, %d mismatched; largest difference %.3g absolute, %.3g relative"
                 % (self.values, self.mismatches, self.max_abs, self.max_rel)]
        lines += ["  " + e for e in self.examples[:limit]]
        if len(self.examples) > limit:
            lines.append("  ... and %d more" % (len(self.examples) - limit))
        if self.nans:
            lines.append("note: %d positions were NaN on both sides" % self.nans)
        lines += ["note: " + n for n in sorted(self.notes)[:5]]
        if self.mismatches:
            return 1, ["DIFFERENT"] + lines
        if not self.values:
            return 2, ["INCONCLUSIVE - no values were compared"] + lines
        if len(self.seen) < 2 and self.values > 1:
            return 2, ["INCONCLUSIVE - every compared value is the same (%s); use inputs that produce real output"
                       % "".join(self.seen)] + lines
        return 0, ["EQUIVALENT (rtol %g, atol %g)" % (self.rtol, self.atol)] + lines


def is_array(x):
    return hasattr(x, "dtype") and hasattr(x, "shape")


def simplify(x):
    """Reduce pandas/polars objects and numpy scalars to dicts, lists, arrays and plain numbers."""
    kind = type(x).__name__
    if kind == "DataFrame" and hasattr(x, "columns"):
        out = {"columns": [str(c) for c in x.columns], "data": {str(c): x[c].to_numpy() for c in x.columns}}
        if hasattr(x, "index"):
            out["index"] = x.index.to_numpy()
        return out
    if kind == "Series" and hasattr(x, "to_numpy"):
        return dict({"values": x.to_numpy()}, **({"index": x.index.to_numpy()} if hasattr(x, "index") else {}))
    if is_array(x) and x.shape == () and hasattr(x, "item"):
        return x.item()
    return x


def load(path, keys):
    ext = os.path.splitext(path)[1].lower()
    try:
        if ext == ".json":
            with open(path, encoding="utf-8-sig") as f:
                data = json.load(f)
        elif ext in (".jsonl", ".ndjson"):
            with open(path, encoding="utf-8-sig") as f:
                data = [json.loads(line) for line in f if line.strip()]
        elif ext == ".csv":
            with open(path, encoding="utf-8-sig", newline="") as f:
                data = [{k: number(v) for k, v in row.items()} for row in csv.DictReader(f)]
        elif ext in (".npy", ".npz"):
            import numpy as np
            data = np.load(path, allow_pickle=False)
            data = data if ext == ".npy" else {k: data[k] for k in data.files}
        else:
            raise ConfigError("unsupported file type %r; use .json .jsonl .csv .npy .npz" % ext)
    except (OSError, ValueError, ImportError) as exc:
        raise ConfigError("cannot load %s: %s" % (path, exc))
    if keys:
        out = {}
        for row in data:
            try:
                k = core.canonical_json([row[c] for c in keys])
            except (KeyError, TypeError):
                raise ConfigError("%s: --key %s not present in every row" % (path, ",".join(keys)))
            if k in out:
                raise ConfigError("%s: --key %s is not unique (%s)" % (path, ",".join(keys), k))
            out[k] = {c: v for c, v in row.items() if c not in keys}
        return out
    return data


def number(text):
    for kind in (int, float):
        try:
            return kind(text)
        except (TypeError, ValueError):
            pass
    return text


def run_functions(args, cmp):
    paths = [os.path.abspath(args.root)]
    while core.SCRIPT_DIR in sys.path:
        sys.path.remove(core.SCRIPT_DIR)
    slow, fast = core.load_function(args.slow, paths), core.load_function(args.fast, paths)
    ctx = [core.load_function(args.setup, paths)()] if args.setup else []
    if args.cases_func:
        cases = list(core.load_function(args.cases_func, paths)())
    elif args.cases:
        with open(args.cases, encoding="utf-8-sig") as f:
            cases = json.load(f)
    else:
        raise ConfigError("give --cases FILE.json (a list) or --cases-func FILE.py:FN")
    if not isinstance(cases, list) or not cases:
        raise ConfigError("cases must be a non-empty list")
    total = {"slow": 0.0, "fast": 0.0}

    def call(name, func, case):
        case = copy.deepcopy(case)  # so neither side can affect the other
        start = time.perf_counter()
        try:
            value = func(*ctx, **case) if args.kwargs else func(case, *ctx)
        except Exception as exc:
            value = {"raised": type(exc).__name__}
            if name == "fast" or args.show_errors:
                traceback.print_exc(limit=-2)
        total[name] += time.perf_counter() - start
        return value
    raised = 0
    for i, case in enumerate(cases):
        a = call("slow", slow, case)
        b = call("fast", fast, case)
        raised += isinstance(a, dict) and list(a) == ["raised"]
        cmp.compare(a, b, "case%d" % i)
    if raised == len(cases):
        raise ConfigError("the slow version raised in every case, so nothing was compared; see --show-errors")
    if raised:
        cmp.notes.add("the slow version raised in %d of %d cases" % (raised, len(cases)))
    s, f = total["slow"], total["fast"]
    return "%d cases; slow %.3fs, fast %.3fs, speedup %.1fx (first call and compile time included)" \
        % (len(cases), s, f, s / f if f else float("inf"))


def main(argv=None):
    core.utf8_console()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("files")
    f.add_argument("before")
    f.add_argument("after")
    f.add_argument("--key", default="", help="comma-separated columns that identify a row, when order may differ")
    g = sub.add_parser("funcs")
    g.add_argument("--slow", required=True, metavar="FILE.py:FN")
    g.add_argument("--fast", required=True, metavar="FILE.py:FN")
    g.add_argument("--setup", metavar="FILE.py:FN", help="run once; result passed to both as a second argument")
    g.add_argument("--cases", metavar="FILE.json", help="list of parameter objects; include edge cases")
    g.add_argument("--cases-func", metavar="FILE.py:FN", help="returns a list of cases (may hold arrays)")
    g.add_argument("--kwargs", action="store_true", help="call fn(**case)")
    g.add_argument("--root", default=".")
    g.add_argument("--show-errors", action="store_true")
    for s in (f, g):
        s.add_argument("--rtol", type=float, default=1e-9)
        s.add_argument("--atol", type=float, default=1e-12)
        s.add_argument("--exact", action="store_true", help="floats must be identical")
        s.add_argument("--tol", action="append", default=[], metavar="FIELD=RTOL[,ATOL]", help="tolerance for one field")
        s.add_argument("--ignore", default="", help="comma-separated fields to skip (reported)")
    args = p.parse_args(argv)
    try:
        tols = {}
        for item in args.tol:
            field, _, nums = item.partition("=")
            try:
                values = [float(x) for x in nums.split(",")]
            except ValueError:
                raise ConfigError("--tol wants FIELD=RTOL[,ATOL], got %r" % item)
            tols[field] = (values[0], values[1] if len(values) > 1 else args.atol)
        ignore = [x for x in args.ignore.split(",") if x]
        cmp = Comparer(0.0 if args.exact else args.rtol, 0.0 if args.exact else args.atol, tols, ignore)
        extra = []
        if args.cmd == "files":
            keys = [k for k in args.key.split(",") if k]
            cmp.compare(load(args.before, keys), load(args.after, keys))
        else:
            extra.append(run_functions(args, cmp))
        if ignore:
            cmp.notes.add("fields not compared: %s" % ", ".join(ignore))
        code, lines = cmp.verdict()
        print("\n".join(lines[:1] + extra + lines[1:]))
        return code
    except ConfigError as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Profile a script or function and print a short ranked summary with likely fixes.

  python fv_hotspots.py script.py --its --args
  python fv_hotspots.py -m package.module args
  python fv_hotspots.py --func strat.py:evaluate --params '{"fast": 5}'
  python fv_hotspots.py --max-seconds 60 slow_script.py    profile only the first minute

Options go before the script. Program output goes to a file, not to the caller.
Standard library only, Python 3.9+.
"""
import argparse
import ast
import cProfile
import contextlib
import json
import os
import pstats
import re
import runpy
import signal
import sys
import threading
import time
import _thread

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fv_core as core  # noqa: E402
from fv_core import ConfigError  # noqa: E402

# (pattern on "file:function", hint). First match wins.
HINTS = [
    (r"WaitForSingleObject|WaitForMultipleObjects|waitpid|_try_wait|select\.(poll|select|epoll)", "waiting on a child process or pool; profile the child instead"),
    (r"time\.sleep", "sleeping; remove, or shorten polling"),
    (r"socket|_ssl|recv_into|urlopen|getaddrinfo", "network wait; save the response once and read it from disk"),
    (r"lock.*acquire|'acquire'", "waiting on a lock or thread"),
    (r"iterrows|itertuples", "pandas row loop; use column arrays, or numba if each row depends on the last"),
    (r"pandas.*(indexing|_ixs|_get_value|fast_xs|__getitem__|series\.py|frame\.py|managers|generic\.py)", "pandas overhead per element; convert to numpy arrays before the loop"),
    (r"pandas.*(apply|_reduce|groupby)", "pandas apply/groupby; use a built-in aggregation or numpy"),
    (r"pandas.*(concat|append)", "repeated concat copies everything; collect in a list, concat once"),
    (r"read_csv|parsers|c_parser|csv", "parsing text; convert once to .npy or parquet and load that"),
    (r"json.*(decode|scan|encode)", "JSON parsing; load once, or cache the parsed form"),
    (r"strptime|dateutil|to_datetime", "date parsing; parse once, with an explicit format"),
    (r"deepcopy|copy\.py", "deep copies; copy only what changes"),
    (r"re/__init__|_compiler|_parser\.py|sre_", "regex compilation; compile once outside the loop"),
    (r"sqlite3|cursor.*execute", "database calls; batch the queries or add an index"),
    (r"pickle|_pickle", "pickling; send less to workers, or use memory-mapped arrays"),
    (r"numpy.*(_wrapreduction|_mean|_std|_var|fromnumeric|_methods)|ufunc.*reduce", "many small numpy calls; use one call on a 2-D or rolling view, or numba"),
    (r"convolve|correlate", "convolution; a cumulative sum gives rolling sums in O(n)"),
    (r"logging|print", "output; reduce logging in the hot path"),
    (r"importlib|<frozen importlib", "imports; keep the process alive between checks"),
    (r"\bsum\b|\bsorted\b|\bmin\b|\bmax\b", "repeated aggregation; keep a running value if inputs overlap"),
]


def source_hints(path, line):
    """Look at the hot function's own source for patterns that matter."""
    try:
        with open(path, "rb") as f:
            tree = ast.parse(f.read())
    except (OSError, SyntaxError, ValueError):
        return []
    func = next((n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                 and line in [n.lineno] + [d.lineno for d in n.decorator_list]), None)
    if func is None:
        return []
    found = []

    def visit(node, depth):
        if isinstance(node, (ast.For, ast.While, ast.ListComp, ast.GeneratorExp)):
            depth += 1
            if depth == 2:
                found.append("nested loops (line %d)" % node.lineno)
        if depth and isinstance(node, ast.Attribute):
            if node.attr in ("iloc", "loc", "iat", "at"):
                found.append(".%s inside a loop (line %d): use a numpy array" % (node.attr, node.lineno))
            elif node.attr in ("concat", "append") and isinstance(node.value, ast.Name) and node.value.id in ("pd", "np"):
                found.append("%s.%s inside a loop (line %d): collect, then join once" % (node.value.id, node.attr, node.lineno))
            elif node.attr in ("read_csv", "read_parquet", "load") and isinstance(node.value, ast.Name) and node.value.id in ("pd", "np", "json", "pickle"):
                found.append("%s.%s inside a loop (line %d): load once" % (node.value.id, node.attr, node.lineno))
        if depth and isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Slice):
            found.append("slices rebuilt in a loop (line %d): a running total or rolling array may avoid it" % node.lineno)
        for child in ast.iter_child_nodes(node):
            visit(child, depth)
    for stmt in func.body:
        visit(stmt, 0)
    kinds = {}
    for f in found:
        kinds.setdefault(re.sub(r" \(line.*", "", f), f)
    out = list(kinds.values())[:3]
    if not out and any(isinstance(n, (ast.For, ast.While)) for n in ast.walk(func)):
        out = ["Python loop: vectorise if steps are independent, numba if each depends on the last"]
    return out


def short(path):
    path = path.replace("\\", "/")
    for folder in ("site-packages/", "dist-packages/"):
        if folder in path:
            return path.split(folder)[-1]
    try:
        rel = os.path.relpath(path).replace("\\", "/")
        return rel if not rel.startswith("../..") else "/".join(path.split("/")[-2:])
    except ValueError:
        return "/".join(path.split("/")[-2:])


def report(profile, wall, top, partial, output):
    stats = pstats.Stats(profile).stats
    libs = core.library_dirs()
    rows = []
    for (path, line, name), (_, calls, own, cum, _) in stats.items():
        if "fv_hotspots" in path or (path == "~" and "Profiler" in name):
            continue
        project = os.path.isfile(path) and not core.in_library(path, libs) and not path.startswith("<")
        label = name.strip("<>") if path == "~" else "%s:%s %s" % (short(path), line, name)
        rows.append({"own": own, "cum": cum, "calls": calls, "path": path, "line": line, "label": label, "project": project})
    total = sum(r["own"] for r in rows) or 1e-9
    print("%s: %.2fs wall under the profiler (which slows small Python calls, so treat shares as approximate)"
          % ("PARTIAL PROFILE, stopped by --max-seconds" if partial else "Profile", wall))
    print("\nWhere the time is spent (self time):")
    told = set()
    for r in sorted(rows, key=lambda r: -r["own"])[:top]:
        share = r["own"] / total
        if share < 0.01:
            break
        hint = next((h for pat, h in HINTS if re.search(pat, "%s:%s" % (r["path"].replace("\\", "/"), r["label"]))), "") \
            if not r["project"] else ""
        hint = "" if hint in told else hint
        told.add(hint)
        print("  %4.1f%% %7.2fs %9d calls  %s%s" % (100 * share, r["own"], r["calls"], r["label"][:90], "\n         -> " + hint if hint else ""))
    mine = [r for r in rows if r["project"] and r["cum"] / total >= 0.03]
    if mine:
        print("\nYour functions (time including what they call; best case if it became free):")
        for r in sorted(mine, key=lambda r: -r["cum"])[:top]:
            share = min(1.0, r["cum"] / total)
            best = "%.1fx" % (1 / (1 - share)) if share < 0.99 else "all of it"
            print("  %4.0f%% %7.2fs %9d calls  %s  [max speedup %s]" % (100 * share, r["cum"], r["calls"], r["label"][:80], best))
            for hint in source_hints(r["path"], r["line"]):
                print("         -> " + hint)
    if wall > 2 * total and wall - total > 1:
        print("\n%.1fs of wall time was outside profiled code: other threads or processes." % (wall - total))
    if output:
        print("\nprogram output: %s" % output)


def main(argv=None):
    core.utf8_console()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--top", type=int, default=8)
    p.add_argument("--max-seconds", type=float, default=0, help="interrupt after this long and report what was seen")
    p.add_argument("--save", help="also write a .pstats file")
    p.add_argument("--out", default=".fastverify", help="folder for program output")
    p.add_argument("--func", metavar="FILE.py:FN")
    p.add_argument("--setup", metavar="FILE.py:FN", help="run once, unprofiled; passed as second argument")
    p.add_argument("--params", default="{}", help="JSON object passed to --func")
    p.add_argument("--kwargs", action="store_true")
    p.add_argument("-m", dest="module", nargs=argparse.REMAINDER)
    p.add_argument("script", nargs=argparse.REMAINDER)
    args = p.parse_args(argv)
    while core.SCRIPT_DIR in sys.path:
        sys.path.remove(core.SCRIPT_DIR)
    try:
        if args.func:
            func = core.load_function(args.func, [os.getcwd()])
            ctx = [core.load_function(args.setup, [os.getcwd()])()] if args.setup else []
            params = json.loads(args.params)
            target = (lambda: func(*ctx, **params)) if args.kwargs else (lambda: func(params, *ctx))
        elif args.module:
            sys.argv = list(args.module)
            sys.path.insert(0, os.getcwd())
            target = lambda: runpy.run_module(args.module[0], run_name="__main__", alter_sys=True)  # noqa: E731
        elif args.script:
            if not os.path.isfile(args.script[0]):
                raise ConfigError("no such script: %s" % args.script[0])
            sys.argv = list(args.script)
            sys.path.insert(0, os.path.dirname(os.path.abspath(args.script[0])))
            target = lambda: runpy.run_path(args.script[0], run_name="__main__")  # noqa: E731
        else:
            raise ConfigError("give a script, -m MODULE or --func FILE.py:FN")
    except (ConfigError, ValueError) as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 2
    os.makedirs(args.out, exist_ok=True)
    output = os.path.join(args.out, "profile-output.txt")
    profile, fired, failure = cProfile.Profile(), [], None

    def stop():
        fired.append(1)
        if hasattr(signal, "pthread_kill"):  # also wakes a sleep or a socket wait
            signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)
        else:
            _thread.interrupt_main()
    if args.max_seconds:  # shells start background jobs with SIGINT ignored
        signal.signal(signal.SIGINT, signal.default_int_handler)
    timer = threading.Timer(args.max_seconds, stop) if args.max_seconds else None
    with open(output, "w", encoding="utf-8", errors="replace") as log, contextlib.redirect_stdout(log):
        start = time.perf_counter()
        if timer:
            timer.daemon = True
            timer.start()
        try:
            profile.runcall(target)
        except KeyboardInterrupt:
            if not fired:
                raise
        except SystemExit as exc:
            if exc.code not in (None, 0):
                failure = "exit code %s" % (exc.code,)
        except Exception as exc:
            failure = "%s: %s" % (type(exc).__name__, exc)
        wall = time.perf_counter() - start
        if timer:
            timer.cancel()
    if args.save:
        profile.dump_stats(args.save)
    report(profile, wall, args.top, bool(fired), output if os.path.getsize(output) else None)
    if failure:
        print("\nthe program failed (%s), so this profile covers only the part that ran" % failure)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

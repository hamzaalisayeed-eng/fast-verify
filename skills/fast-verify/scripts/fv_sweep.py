#!/usr/bin/env python3
"""Run a check function over many parameter sets: parallel, cached, resumable, labelled honestly.

  python fv_sweep.py run --func strat.py:evaluate --grid grid.json --data prices.npy --workers 4
  python fv_sweep.py status            one line, for background runs
  python fv_sweep.py explain ...       what the cache key covers (same options as run)
  python fv_sweep.py clear             delete the cache
  python fv_sweep.py tips              the first-run tips again

The function takes one dict of parameters and returns something JSON-serialisable. Workers are
separate interpreters that import the file, so no __main__ guard or pickling is involved.
Standard library only, Python 3.9+.
"""
import argparse
import collections
import importlib.util
import itertools
import json
import math
import operator
import os
import queue
import random
import re
import signal
import sqlite3
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fv_core as core  # noqa: E402
from fv_core import ConfigError, canonical_json  # noqa: E402

THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
               "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS", "POLARS_MAX_THREADS", "RAYON_NUM_THREADS")
COMMIT_EVERY = 0.5  # seconds of finished work that a hard kill can lose


# --------------------------------------------------------------------------- cache

class Cache:
    def __init__(self, folder):
        os.makedirs(folder, exist_ok=True)
        ignore = os.path.join(folder, ".gitignore")
        if not os.path.exists(ignore):
            with open(ignore, "w", encoding="utf-8") as f:
                f.write("*\n")
        self.path = os.path.join(folder, "cache.sqlite")
        try:
            self.db = sqlite3.connect(self.path, timeout=30)
            try:
                self.db.execute("PRAGMA journal_mode=WAL")
                self.db.execute("PRAGMA synchronous=NORMAL")
            except sqlite3.OperationalError:
                pass  # e.g. network drives; the default journal still works
            self.db.execute("CREATE TABLE IF NOT EXISTS results (key TEXT PRIMARY KEY, func TEXT, "
                            "params TEXT, status TEXT, result TEXT, err TEXT, elapsed REAL, created REAL)")
            self.db.execute("CREATE INDEX IF NOT EXISTS by_func ON results (func, params)")
            self.db.commit()
        except sqlite3.DatabaseError as exc:
            raise ConfigError("cache %s is unusable (%s); run 'clear' or use another --out" % (self.path, exc))

    def load(self, keys):
        found = {}
        for i in range(0, len(keys), 500):
            part = keys[i:i + 500]
            for row in self.db.execute("SELECT key,status,result,err,elapsed FROM results WHERE key IN (%s)"
                                       % ",".join("?" * len(part)), part):
                found[row[0]] = row[1:]
        return found

    def save(self, rows):
        self.db.executemany("INSERT OR REPLACE INTO results VALUES (?,?,?,?,?,?,?,?)", rows)
        self.db.commit()

    def drop(self, keys):
        self.db.executemany("DELETE FROM results WHERE key=?", [(k,) for k in keys])
        self.db.commit()

    def history(self, func):
        """Latest status and result per parameter set, under any version of the code."""
        return {p: (s, r) for p, s, r in self.db.execute(
            "SELECT params,status,result FROM results WHERE func=? ORDER BY created", (func,))}


# --------------------------------------------------------------------------- worker pool

def exit_reason(code):
    if code is not None and code < 0:  # POSIX: ended by a signal
        try:
            name = signal.Signals(-code).name
        except ValueError:
            name = "signal %d" % -code
        return name + (", often out of memory" if name == "SIGKILL" else "")
    return "exit code %s" % code


class Worker:
    def __init__(self, pool, number):
        self.pool, self.number = pool, number
        self.task, self.deadline, self.ready = None, None, False
        self.log_path = os.path.join(pool.log_dir, "worker-%d.log" % number)
        self.log = open(self.log_path, "ab")
        flags = {"start_new_session": True} if os.name != "nt" else \
                {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
        self.proc = subprocess.Popen(
            [sys.executable, "-u", os.path.join(core.SCRIPT_DIR, "fv_worker.py")],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, env=pool.env, **flags)
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()
        self.deadline = time.monotonic() + pool.setup_timeout
        self.send(pool.config)

    def _read(self):
        for line in self.proc.stdout:
            try:
                self.pool.events.put((self, json.loads(line)))
            except ValueError:
                pass
        self.proc.wait()
        self.pool.events.put((self, {"t": "exit", "code": self.proc.returncode}))

    def send(self, msg):
        try:
            self.proc.stdin.write((json.dumps(msg) + "\n").encode())
            self.proc.stdin.flush()
        except OSError:
            pass  # the exit event reports it

    def kill(self):
        """Kill the worker and anything it started."""
        if self.proc.poll() is None:
            try:
                if os.name == "nt":
                    subprocess.run(["taskkill", "/T", "/F", "/PID", str(self.proc.pid)],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=20)
                else:
                    os.killpg(self.proc.pid, signal.SIGKILL)
            except (OSError, subprocess.SubprocessError):
                pass
            if self.proc.poll() is None:
                self.proc.kill()
        self.close()

    def reap_group(self):
        """After a crash, end children the worker left behind (POSIX; Windows keeps no such group)."""
        if os.name != "nt":
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except OSError:
                pass

    def close(self):
        for f in (self.proc.stdin, self.log):
            try:
                f.close()
            except OSError:
                pass

    def log_tail(self, lines=12):
        with open(self.log_path, "rb") as f:
            return b"\n".join(f.read()[-4000:].splitlines()[-lines:]).decode("utf-8", "replace")


class Pool:
    """Runs tasks in persistent worker processes; a crash or timeout costs only its own task."""

    def __init__(self, config, workers, timeout, setup_timeout, threads, log_dir):
        self.config, self.size, self.timeout = config, workers, timeout
        self.setup_timeout, self.log_dir = setup_timeout, log_dir
        self.events, self.workers, self.spawned, self.peak = queue.Queue(), [], 0, 0
        self.env = dict(os.environ, PYTHONIOENCODING="utf-8")
        self.env.setdefault("PYTHONHASHSEED", "0")
        for var in THREAD_VARS:
            self.env[var] = str(threads)
        os.makedirs(log_dir, exist_ok=True)

    def _spawn(self):
        self.workers.append(Worker(self, self.spawned % self.size))
        self.spawned += 1

    def run(self, tasks, on_done, tick, stop=lambda: False):
        """tasks: [(id, params)]. on_done(id, status, result_json, err, elapsed, untracked)."""
        pending, outstanding = collections.deque(tasks), len(tasks)
        try:
            for _ in range(min(self.size, outstanding)):
                self._spawn()
            while outstanding and not stop():
                try:
                    worker, msg = self.events.get(timeout=0.1)
                except queue.Empty:
                    worker = None
                if worker is not None and worker in self.workers:
                    kind = msg["t"]
                    if kind == "init_error":
                        raise ConfigError("the check could not be loaded in a worker:\n" + msg["err"].strip())
                    if kind == "exit":
                        self.workers.remove(worker)
                        worker.reap_group()
                        worker.close()
                        if not worker.ready:
                            raise ConfigError("worker died (%s) while loading the check:\n%s"
                                              % (exit_reason(msg["code"]), worker.log_tail()))
                        if worker.task:
                            on_done(worker.task[0], "crash", None, "worker process died, %s (log: %s)"
                                    % (exit_reason(msg["code"]), worker.log_path), None, [])
                            outstanding -= 1
                        if pending:
                            self._spawn()
                    else:
                        if kind == "done":
                            self.peak = max(self.peak, msg["peak"])
                            on_done(msg["id"], "ok" if msg["ok"] else "error", msg.get("result"),
                                    msg.get("err"), msg["elapsed"], msg["untracked"])
                            outstanding -= 1
                        worker.ready, worker.task, worker.deadline = True, None, None
                        if pending:
                            worker.task = pending.popleft()
                            if self.timeout:
                                worker.deadline = time.monotonic() + self.timeout
                            worker.send({"id": worker.task[0], "params": worker.task[1]})
                now = time.monotonic()
                for worker in [w for w in self.workers if w.deadline and now > w.deadline]:
                    self.workers.remove(worker)
                    worker.kill()
                    if not worker.ready:
                        raise ConfigError("loading the check took longer than --setup-timeout %gs" % self.setup_timeout)
                    on_done(worker.task[0], "timeout", None, "exceeded --timeout %gs" % self.timeout,
                            self.timeout, [])
                    outstanding -= 1
                    if pending:
                        self._spawn()
                tick()
        finally:
            self.shutdown()

    def shutdown(self):
        idle = [w for w in self.workers if w.ready and not w.task]
        for w in idle:
            w.send({"t": "stop"})
        limit = time.monotonic() + 3
        for w in idle:
            try:
                w.proc.wait(max(0.05, limit - time.monotonic()))
            except subprocess.TimeoutExpired:
                pass
        for w in self.workers:
            w.kill()
        self.workers = []


# --------------------------------------------------------------------------- metrics

OPS = {">=": operator.ge, "<=": operator.le, "==": operator.eq, "!=": operator.ne,
       ">": operator.gt, "<": operator.lt}


def metric(result, name):
    for part in name.split(".") if name else ():
        if not isinstance(result, dict) or part not in result:
            return None
        result = result[part]
    return result if isinstance(result, (int, float)) else None


def parse_accept(text):
    rules = []
    for clause in re.split(r"\s+and\s+|,", text or ""):
        if clause.strip():
            m = re.fullmatch(r"\s*([\w.]+)\s*(>=|<=|==|!=|>|<)\s*(\S+)\s*", clause)
            try:
                rules.append((m.group(1), OPS[m.group(2)], float(m.group(3))))
            except (AttributeError, ValueError):
                raise ConfigError("cannot read --accept clause %r; expected e.g. \"sharpe > 1 and trades >= 30\"" % clause)
    return rules


def accepted(result, rules):
    for name, op, limit in rules:
        value = metric(result, name)
        if value is None:
            raise ConfigError("--accept uses %r but a result has no such number: %s"
                              % (name, json.dumps(result)[:200]))
        if math.isnan(value) or not op(value, limit):
            return False
    return True


# --------------------------------------------------------------------------- run

def read_grid(args):
    if args.params_func:
        return [dict(p) for p in core.load_function(args.params_func, [os.path.abspath(args.root)])()]
    if not args.grid:
        raise ConfigError("give --grid FILE.json or --params-func FILE.py:function")
    text = args.grid
    if not text.lstrip().startswith(("{", "[")):
        try:
            with open(text, encoding="utf-8-sig") as f:
                text = f.read()
        except OSError as exc:
            raise ConfigError("cannot read grid: %s" % exc)
    try:
        spec = json.loads(text)
    except ValueError as exc:
        raise ConfigError("grid is not valid JSON: %s" % exc)
    if isinstance(spec, dict):
        names = list(spec)
        axes = [spec[n] if isinstance(spec[n], list) else [spec[n]] for n in names]
        return [dict(zip(names, combo)) for combo in itertools.product(*axes)]
    if isinstance(spec, list) and all(isinstance(p, dict) for p in spec):
        return spec
    raise ConfigError("grid must be {name: [values]} or a list of parameter objects")


class Run:
    def __init__(self, args):
        self.args = args
        self.rules = parse_accept(args.accept)
        if args.stop_on_fail and not self.rules:
            raise ConfigError("--stop-on-fail needs --accept, to know what failing means")
        if args.stop_on_fail and args.screen:
            raise ConfigError("--stop-on-fail and --screen do not combine: a screen reject is not a verdict")
        params = read_grid(args)
        try:
            texts = [canonical_json(p) for p in params]
        except TypeError as exc:
            raise ConfigError("parameters must be JSON values: %s" % exc)
        unique = dict(zip(texts, params))
        self.duplicates = len(params) - len(unique)
        self.params, self.texts = list(unique.values()), list(unique)
        if not self.params:
            raise ConfigError("the grid is empty, nothing would be verified")
        self.rows = [{"i": i, "params": p, "status": "not_run", "stage": None, "result": None}
                     for i, p in enumerate(self.params)]
        self.out = os.path.abspath(args.out)
        self.cache = Cache(self.out)
        self.name = args.name or os.path.splitext(os.path.basename(args.func.rpartition(":")[0]))[0] \
            + "." + args.func.rpartition(":")[2]
        self.dir = os.path.join(self.out, "runs", re.sub(r"[^\w.-]", "_", self.name))
        os.makedirs(self.dir, exist_ok=True)
        self.status_path = os.path.join(self.out, "status.json")
        self.started, self.last_print, self.last_beat = time.time(), time.monotonic(), 0
        self.untracked, self.notes = collections.Counter(), []
        self.cpu_seconds, self.cached, self.executed, self.peak = 0.0, 0, 0, 0
        self.stopped = False

    def fingerprint(self, ref):
        a = self.args
        return core.Fingerprint([ref, a.setup], a.data, a.root, a.env, a.salt, a.threads, a.seed,
                                {"kwargs": a.kwargs, "hashseed": os.environ.get("PYTHONHASHSEED", "0")})

    def beat(self, state, stage="", done=0, total=0, executed=0, seconds=0.0, failed=0, force=False):
        now = time.monotonic()
        due = now - self.last_print >= self.args.progress_every
        if not (force or due or now - self.last_beat >= 2):
            return
        self.last_beat = now
        eta = None
        if executed:
            eta = (total - done) * (seconds / executed) / min(self.args.workers, max(1, total - done))
        info = {"name": self.name, "state": state, "stage": stage, "done": done, "total": total,
                "failed": failed, "eta_s": eta, "pid": os.getpid(), "updated": time.time(),
                "elapsed_s": time.time() - self.started}
        tmp = "%s.%d" % (self.status_path, os.getpid())
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(info, f)
            os.replace(tmp, self.status_path)
        except OSError:
            pass  # a reader has it open on Windows; the next beat will do
        if due and state == "running":
            self.last_print = now
            print(describe(info), file=sys.stderr, flush=True)

    def stage(self, label, ref, indexes, on_result=None):
        """Fill self.rows for indexes, from the cache where sound. Returns {index: (status, result)}."""
        args, fp = self.args, self.fingerprint(ref)
        func_id = canonical_json(fp.parts["functions"][:1])
        keys = {i: fp.key(self.params[i]) for i in indexes}
        results, todo = {}, []

        def finish(i, status, result, err):
            results[i] = (status, result)
            row = self.rows[i]
            row.update(status=status, stage=label, result=result)
            row.pop("error", None)
            if err:
                row["error"] = err
            if on_result:
                on_result(i, status, result)

        hits = {} if args.no_cache else self.cache.load(list(keys.values()))
        for i in indexes:
            hit = hits.get(keys[i])
            if hit and (hit[0] == "ok" or args.skip_failed):
                finish(i, hit[0], json.loads(hit[1]) if hit[1] else None, hit[2])
            else:
                todo.append(i)
        n_cached = len(results)
        self.cached += n_cached
        recheck = []
        if args.recheck and n_cached:
            ok = [i for i in results if results[i][0] == "ok"]
            recheck = random.Random(args.seed).sample(ok, min(args.recheck, len(ok)))
        if args.stop_on_fail:  # whatever failed last time is the quickest route to a verdict
            past = self.cache.history(func_id)

            def failed_before(i):
                status, result = past.get(self.texts[i], ("ok", None))
                return status != "ok" or (result and not accepted(json.loads(result), self.rules))
            todo.sort(key=lambda i: not failed_before(i))
        buffer, last_commit = [], [time.monotonic()]
        count = collections.Counter()
        seconds, mismatched = [0.0], []

        def commit(deep=False):
            # Results are stored only if every tracked file still matches what was hashed.
            changed = fp.changed_files(deep)
            if changed:
                buffer.clear()
                if deep:
                    self.cache.drop([keys[i] for i in todo])
                raise ConfigError("tracked files changed while the sweep was running, so its results are "
                                  "mixed and the unsaved ones were discarded; run again: %s" % ", ".join(changed[:5]))
            if buffer:
                self.cache.save(buffer)
                buffer.clear()
            last_commit[0] = time.monotonic()

        def on_done(i, status, text, err, elapsed, untracked):
            self.executed += 1
            count["done"] += 1
            seconds[0] += elapsed or 0
            if i in recheck_set:
                if status != "ok" or text_norm(text) != text_norm(json.dumps(results[i][1])):
                    mismatched.append(i)
                return
            count["failed"] += status != "ok"
            if untracked:
                self.untracked.update(untracked)
            if not untracked or args.allow_untracked:
                buffer.append((keys[i], func_id, self.texts[i], status, text, err, elapsed, time.time()))
            finish(i, status, json.loads(text) if text else None, err)

        def tick():
            if buffer and time.monotonic() - last_commit[0] >= COMMIT_EVERY:
                commit()
            self.beat("running", label, n_cached + count["done"], len(indexes) + len(recheck),
                      count["done"], seconds[0], count["failed"])

        recheck_set = set(recheck)
        work = recheck + todo
        if work and not self.stopped:
            pool = Pool({"func": ref, "setup": args.setup, "paths": fp.paths[::-1], "tracked": fp.tracked(),
                         "ignore": args.ignore_read, "seed": args.seed, "kwargs": args.kwargs},
                        min(args.workers, len(work)), args.timeout, args.setup_timeout, args.threads,
                        os.path.join(self.dir, "logs"))
            try:
                pool.run([(i, self.params[i]) for i in work], on_done, tick, lambda: self.stopped)
            except KeyboardInterrupt:
                commit()
                raise
            commit(deep=True)
            self.peak = max(self.peak, pool.peak)
        self.cpu_seconds += seconds[0]
        if fp.unknown_libs:
            self.notes.append("no version found for: %s (not in the cache key; use --salt or --data)"
                              % ", ".join(sorted(set(fp.unknown_libs))))
        if mismatched:
            self.cache.drop([keys[i] for i in indexes])
            raise ConfigError(
                "RECHECK FAILED: %d of %d cached results did not reproduce, e.g. %s. The check depends on "
                "something outside the cache key (time, unseeded randomness, environment, services). "
                "Its cached results were deleted." % (len(mismatched), len(recheck), self.texts[mismatched[0]]))
        if recheck:
            self.notes.append("recheck: %d cached results re-executed and identical" % len(recheck))
        return results

    def execute(self):
        args, everything = self.args, list(range(len(self.params)))
        chosen = everything
        if args.sample and args.sample < len(everything):
            chosen = sorted(random.Random(args.seed).sample(everything, args.sample))
        audit = []
        rejected = []
        if args.screen:
            def verdict(value):
                value = value.get("pass") if isinstance(value, dict) else value
                if not isinstance(value, bool):
                    raise ConfigError("--screen must return True/False or a dict with a boolean 'pass'")
                return value
            screened = self.stage("screen", args.screen, chosen)
            # A screen that errors has not shown anything, so those go on to the full check.
            rejected = [i for i, (s, r) in screened.items() if s == "ok" and not verdict(r)]
            broken = sum(s != "ok" for s, _ in screened.values())
            if broken:
                self.notes.append("%d screens failed to run; those sets went to the full check" % broken)
            audit = sorted(random.Random(args.seed + 1).sample(sorted(rejected), min(args.audit, len(rejected))))
            skip = set(rejected) - set(audit)
            for i in skip:
                self.rows[i]["status"] = "screened_out"
            chosen = [i for i in chosen if i not in skip]
            for i in chosen:
                self.rows[i].update(status="not_run", stage=None, result=None)

        def judge(i, status, result):
            ok = status == "ok" and accepted(result, self.rules)
            self.rows[i]["accepted"] = ok
            if args.stop_on_fail and not ok:
                self.stopped = True
        self.stage("full", args.func, chosen, judge if self.rules else None)
        for i in audit:
            self.rows[i]["audit"] = True
        return self.report(len(rejected), audit)

    # ----------------------------------------------------------------------- reporting

    def report(self, n_rejected, audit):
        args, rows = self.args, self.rows
        path = os.path.join(self.dir, "results.jsonl")
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        n, count = len(rows), collections.Counter(r["status"] for r in rows)
        failed = count["error"] + count["crash"] + count["timeout"]
        wall = time.time() - self.started
        out = []
        if count["ok"] == n:
            coverage = "FULL"
            out.append("COVERAGE: FULL - all %d parameter sets ran the full check" % n)
        elif count["ok"] + failed == n:
            coverage = "INCOMPLETE"
            out.append("COVERAGE: INCOMPLETE - %d of %d completed the full check, %d failed to run" % (count["ok"], n, failed))
        else:
            coverage = "PARTIAL"
            why = [t % c for t, c in (("%d rejected by the screen only", count["screened_out"]),
                                      ("%d never run", count["not_run"]), ("%d failed to run", failed)) if c]
            out.append("COVERAGE: PARTIAL - %d of %d completed the full check (%s). Not verified: the rest."
                       % (count["ok"], n, ", ".join(why)))
        out.append("%d executed, %d from cache, %s of work in %s wall, %d worker(s), peak %d MB each"
                   % (self.executed, self.cached, dur(self.cpu_seconds), dur(wall), args.workers, self.peak))
        if self.duplicates:
            out.append("%d duplicate parameter sets collapsed" % self.duplicates)
        verdict = None
        if self.rules:
            good = sum(bool(r.get("accepted")) for r in rows)
            judged = count["ok"] + failed
            out.append("ACCEPT %s: %d pass, %d do not, of %d fully checked" % (args.accept, good, judged - good, judged))
            if args.stop_on_fail:
                verdict = "FAIL" if judged > good else ("PASS" if coverage == "FULL" else "UNDECIDED")
                bad = next((r for r in rows if r.get("accepted") is False), None)
                out.append("VERDICT (every set must pass): %s%s" % (
                    verdict, " - stopped at %s" % json.dumps(bad["params"]) if bad else ""))
        if n_rejected:
            if not audit:
                out.append("Screen audit: OFF, false-rejection rate unknown")
            elif self.rules:
                wrong = sum(bool(rows[i].get("accepted")) for i in audit)
                bound = "" if wrong else "; with 0 found, up to ~%d%% could still be wrong (95%%)" % \
                    min(100, round(100 * (1 - 0.05 ** (1 / len(audit)))))
                out.append("Screen audit: %d of %d randomly re-checked rejects would have passed the full check%s"
                           % (wrong, len(audit), bound if len(audit) < n_rejected else ""))
                if wrong:
                    out.append("  -> the screen drops good candidates; loosen it or run without --screen")
            else:
                out.append("Screen audit: %d rejects got the full check, see \"audit\" rows; add --accept to judge them" % len(audit))
        groups = collections.defaultdict(list)
        for r in rows:
            if r.get("error"):
                groups[(r["status"], re.sub(r"\d+", "#", r["error"].split(" at ")[0])[:100])].append(r)
        for (status, _), members in sorted(groups.items(), key=lambda kv: -len(kv[1]))[:5]:
            out.append("%s x%d: %s | e.g. %s" % (status.upper(), len(members), members[0]["error"], json.dumps(members[0]["params"])))
        if len(groups) > 5:
            out.append("... and %d more kinds of failure" % (len(groups) - 5))
        if args.rank:
            name, _, direction = args.rank.partition(":")
            sign = 1 if direction == "min" else -1
            scored = [(metric(r["result"], name), r) for r in rows if r["status"] == "ok"]
            if scored and all(v is None for v, _ in scored):
                raise ConfigError("--rank %r is not a number in the results: %s" % (name, json.dumps(scored[0][1]["result"])[:200]))
            scored = sorted(((v, r) for v, r in scored if v is not None and not math.isnan(v)), key=lambda x: sign * x[0])
            out.append("Top %d by %s:" % (min(args.top, len(scored)), args.rank))
            out += ["  %.6g  %s" % (v, json.dumps(r["params"])) for v, r in scored[:args.top]]
            path_, fn = core.parse_ref(args.func)
            seen = set(self.cache.history(canonical_json([[core.module_location(path_)[1], fn]])))
            tried = len(seen | {self.texts[r["i"]] for r in rows if r["status"] != "not_run"})
            if tried > 20:
                out.append("Selection: this is the best of %d sets tried so far; judge it as such (multiple testing)" % tried)
        if self.untracked:
            out.append("NOT CACHED: results used inputs outside the cache key. Declare them with --data, or if irrelevant --ignore-read:")
            out += ["  %s" % p for p, _ in self.untracked.most_common(6)]
        if self.executed > 50 and self.cpu_seconds / self.executed < 0.002:
            self.notes.append("tasks average under 2 ms, so process overhead dominates; batch several sets per call or vectorise across them")
        out += ["note: " + n for n in dict.fromkeys(self.notes)]
        out.append("results: %s" % path)
        summary = {"coverage": coverage, "counts": dict(count), "total": n, "executed": self.executed,
                   "cached": self.cached, "work_s": self.cpu_seconds, "wall_s": wall, "verdict": verdict,
                   "screen_rejected": n_rejected, "audited": len(audit), "untracked": sorted(self.untracked)}
        with open(os.path.join(self.dir, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=1)
        self.beat("finished: " + coverage, "full", count["ok"] + failed, n, failed=failed, force=True)
        print("\n".join(out))
        if verdict == "FAIL" or failed:
            return 1
        return 3 if args.require_full and coverage != "FULL" else 0


def text_norm(text):
    return canonical_json(json.loads(text))


def dur(s):
    if s < 60:
        return "%.1fs" % s
    return "%dm%02ds" % divmod(int(s), 60) if s < 3600 else "%dh%02dm" % divmod(int(s) // 60, 60)


def describe(info):
    text = "[fv] %s: %s" % (info["name"], info["state"])
    if info["total"]:
        text += " %s %d/%d" % (info["stage"], info["done"], info["total"])
    if info["failed"]:
        text += ", %d failed" % info["failed"]
    text += ", elapsed %s" % dur(info["elapsed_s"])
    if info["state"] == "running" and info["eta_s"] is not None:
        text += ", ETA %s" % dur(info["eta_s"])
    return text


def cmd_status(args):
    try:
        with open(os.path.join(args.out, "status.json"), encoding="utf-8") as f:
            info = json.load(f)
    except (OSError, ValueError):
        raise ConfigError("no run found in %s" % os.path.abspath(args.out))
    print(describe(info))
    quiet = time.time() - info["updated"]
    if info["state"] == "running" and quiet > 30:
        print("no heartbeat for %s: the sweep was probably killed. The same command resumes it." % dur(quiet))
        return 1
    return 0


def cmd_explain(args):
    fp = core.Fingerprint([args.func, args.setup], args.data, args.root, args.env, args.salt, args.threads, args.seed)
    print("In the cache key, besides the parameters:")
    for title, items in (("code (syntax tree)", fp.parts["code"]), ("data (bytes)", fp.parts["data"])):
        print("  %s: %d file(s)" % (title, len(items)))
        for label, digest in items[:15]:
            print("    %s %s" % (digest[:10], label))
        if len(items) > 15:
            print("    ... %d more" % (len(items) - 15))
    print("  libraries: %s" % (", ".join("%s %s" % kv for kv in sorted(fp.libs.items())) or "none"))
    print("  python/platform: %s" % " ".join(map(str, fp.parts["python"])))
    print("  env: %s  seed: %s  threads: %s  salt: %r" % (fp.parts["env"] or "none", args.seed, args.threads, args.salt))
    if fp.unknown_libs:
        print("  UNKNOWN version, not in key: %s" % ", ".join(sorted(set(fp.unknown_libs))))
    print("Seen at run time and refused caching if undeclared: other files opened through Python, dynamically\n"
          "imported modules, non-local network connections, subprocesses.\n"
          "Not detected: undeclared env vars, clock, unseeded generators, localhost services, files opened by\n"
          "native code (DuckDB, Arrow, Polars), hardware and drivers. Declare with --data/--env/--salt.")
    return 0


def cmd_clear(args):
    removed = 0
    for name in ("cache.sqlite", "cache.sqlite-wal", "cache.sqlite-shm", "status.json"):
        path = os.path.join(args.out, name)
        if os.path.exists(path):
            os.remove(path)
            removed += 1
    print("removed %d cache file(s) from %s; run reports were kept" % (removed, os.path.abspath(args.out)))
    return 0


def tips():
    lines = ["fast-verify tips (shown once; 'fv_sweep.py tips' repeats them):",
             "- Try --sample 5 first: it catches errors and shows the total time.",
             "- Declare every file the check reads with --data, or results are not reused.",
             "- Keep the slow version until fv_compare.py says EQUIVALENT; use --recheck 3 before trusting old results."]
    if not importlib.util.find_spec("numba"):
        lines.append("- Optional: 'pip install numba' compiles bar-by-bar loops.")
    return "\n".join(lines)


def first_run_tips(folder):
    """Once per cache folder, on stderr. If that cannot be remembered, stay quiet rather than nag."""
    try:
        os.close(os.open(os.path.join(folder, "tips-shown"), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        print(tips(), file=sys.stderr, flush=True)
    except (OSError, ValueError):
        pass


def cmd_tips(args):
    print(tips())
    return 0


def positive(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def main(argv=None):
    core.utf8_console()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("run", "explain"):
        r = sub.add_parser(name)
        r.add_argument("--func", required=True, metavar="FILE.py:FN", help="the full check: fn(params) -> result")
        r.add_argument("--setup", metavar="FILE.py:FN", help="runs once per worker; its return value is passed too: fn(params, ctx)")
        r.add_argument("--data", action="append", default=[], metavar="PATH", help="file or folder the check reads; hashed into the key (repeatable)")
        r.add_argument("--env", action="append", default=[], metavar="NAME", help="environment variable that matters (repeatable)")
        r.add_argument("--salt", default="", help="any text; change it to invalidate the cache by hand")
        r.add_argument("--root", default=".", help="project folder for imports (default: current)")
        r.add_argument("--threads", type=positive, default=1, help="BLAS/numba/polars threads per worker (default 1)")
        r.add_argument("--seed", type=int, default=0, help="base seed; each task derives its own from its parameters")
        r.add_argument("--grid", help='JSON file or text: {"a": [1,2]} (product) or a list of objects')
        if name == "explain":
            continue
        r.add_argument("--params-func", metavar="FILE.py:FN", help="returns an iterable of parameter dicts")
        r.add_argument("--kwargs", action="store_true", help="call fn(**params), or fn(ctx, **params)")
        r.add_argument("--workers", type=positive, default=max(1, min(8, (os.cpu_count() or 2) // 2)))
        r.add_argument("--timeout", type=float, default=0, help="seconds per parameter set (default none)")
        r.add_argument("--setup-timeout", type=float, default=600)
        r.add_argument("--screen", metavar="FILE.py:FN", help="cheap check returning a bool; rejects skip the full check")
        r.add_argument("--audit", type=int, default=5, help="random screen rejects to run in full anyway (default 5)")
        r.add_argument("--sample", type=positive, help="only run N random sets (reported as PARTIAL)")
        r.add_argument("--accept", help='pass rule, e.g. "sharpe > 1 and trades >= 30"')
        r.add_argument("--stop-on-fail", action="store_true", help="every set must pass: stop at the first that does not")
        r.add_argument("--rank", metavar="METRIC[:min]", help="show the best sets by this result field")
        r.add_argument("--top", type=int, default=5)
        r.add_argument("--no-cache", action="store_true", help="recompute everything (still stores results)")
        r.add_argument("--recheck", type=int, default=0, metavar="N", help="re-execute N cached results and require identical output")
        r.add_argument("--skip-failed", action="store_true", help="do not retry stored errors, crashes and timeouts")
        r.add_argument("--allow-untracked", action="store_true", help="cache even if undeclared inputs were seen (unsound)")
        r.add_argument("--ignore-read", action="append", default=[], metavar="GLOB", help="undeclared input that does not affect results")
        r.add_argument("--require-full", action="store_true", help="exit 3 unless coverage is FULL")
        r.add_argument("--progress-every", type=float, default=15)
        r.add_argument("--name")
    for name in ("status", "clear", "tips"):
        sub.add_parser(name)
    for r in sub.choices.values():
        r.add_argument("--out", default=".fastverify", help="cache and reports folder (default .fastverify)")
    args = p.parse_args(argv)
    try:
        if args.cmd == "run":
            for name in ("SIGTERM", "SIGHUP"):  # being stopped is an interruption: save, then resume later
                number = getattr(signal, name, None)
                if number and threading.current_thread() is threading.main_thread() \
                        and signal.getsignal(number) != signal.SIG_IGN:  # nohup ignores SIGHUP on purpose
                    signal.signal(number, signal.default_int_handler)
            run = Run(args)
            try:
                code = run.execute()
                first_run_tips(run.out)
                return code
            except KeyboardInterrupt:
                run.beat("interrupted", force=True)
                print("interrupted; finished results are saved, the same command resumes", file=sys.stderr)
                return 130
            except ConfigError:
                run.beat("failed", force=True)
                raise
        return {"status": cmd_status, "explain": cmd_explain, "clear": cmd_clear, "tips": cmd_tips}[args.cmd](args)
    except ConfigError as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

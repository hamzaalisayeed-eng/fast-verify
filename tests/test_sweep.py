"""Failure isolation, resume after a kill, staging and honest labels."""
import json
import multiprocessing
import os
import signal
import subprocess
import sys
import time
import unittest

from helper import Case


class Isolation(Case):
    def test_crash_exception_exit_and_noise(self):
        self.write("chk.py", """
            import os, sys
            def check(p):
                print('{"t": "done"} noise')
                os.write(1, b"raw noise\\n")
                if p["x"] == 1: os._exit(9)
                if p["x"] == 2: raise ValueError("bad window")
                if p["x"] == 3: sys.exit("bye")
                if p["x"] == 4: return {"f": float("nan"), "i": sys.stdin.read()}
                return {"f": 0.1 + 0.2}
            """)
        text = self.sweep(grid='{"x": [1, 2, 3, 4, 5, 6]}', code=1)
        self.assertEqual([r["status"] for r in self.rows()], ["crash", "error", "error", "ok", "ok", "ok"])
        self.assertIn("COVERAGE: INCOMPLETE - 3 of 6", text)
        self.assertIn("ValueError: bad window at chk.py:7", text)
        self.assertNotIn("noise", text)
        self.assertEqual(self.results()[4]["f"], 0.1 + 0.2)
        self.assertRan(self.sweep(grid='{"x": [1, 2, 3, 4, 5, 6]}', code=1), 3, 3)  # failures are retried

    def test_timeout_kills_child_processes_too(self):
        self.write("chk.py", """
            import subprocess, sys, time
            def check(p):
                if p["x"] == 2:
                    subprocess.run([sys.executable, "-c", "import time; open('began','w').close(); time.sleep(6); open('late','w').close()"])
                return p["x"]
            """)
        text = self.sweep("--timeout", "3", "--ignore-read", "subprocess:*", code=1)
        self.assertEqual([r["status"] for r in self.rows()], ["ok", "timeout", "ok", "ok"])
        self.assertIn("exceeded --timeout 3s", text)
        time.sleep(max(0, os.path.getmtime(self.path("began")) + 8 - time.time()))
        self.assertFalse(os.path.exists(self.path("late")))

    def test_check_may_use_multiprocessing(self):
        self.write("chk.py", """
            import multiprocessing as mp
            def square(x):
                return x * x
            def check(p):
                with mp.get_context(p["method"]).Pool(2) as pool:
                    return pool.map(square, [1, 2, 3])
            """)
        methods = multiprocessing.get_all_start_methods()
        if sys.platform == "darwin":
            methods.remove("fork")  # macOS system libraries do not support it reliably
        self.sweep("--timeout", "60", grid=json.dumps({"method": methods}))
        self.assertEqual(self.results(), [[1, 4, 9]] * len(methods))

    @unittest.skipUnless(hasattr(os, "fork"), "needs fork")
    def test_crash_is_seen_while_a_forked_child_lives(self):
        self.write("chk.py", """
            import os, time
            def check(p):
                if p["x"] == 2:
                    if os.fork() == 0:
                        time.sleep(5)
                        open("late", "w").close()
                        os._exit(0)
                    time.sleep(.2)
                    os.kill(os.getpid(), 9)
                return p["x"]
            """)
        start = time.time()
        text = self.sweep(code=1)
        self.assertEqual([r["status"] for r in self.rows()], ["ok", "crash", "ok", "ok"])
        self.assertIn("SIGKILL", text)
        time.sleep(max(0, start + 9 - time.time()))
        self.assertFalse(os.path.exists(self.path("late")))

    def test_peak_memory_unit(self):
        self.write("chk.py", "KEEP = bytearray(b'x') * (100 << 20)\ndef check(p):\n    return 1\n")
        peak = int(self.sweep().split("peak ")[1].split(" MB")[0])
        self.assertTrue(100 <= peak < 1000, peak)

    def test_load_errors_are_reported_once(self):
        self.write("chk.py", "import nonexistent_mod\ndef check(p):\n    return 1\n")
        text = self.sweep(code=2)
        self.assertEqual(text.count("ModuleNotFoundError"), 1)
        self.write("chk.py", "import os\nos._exit(4)\n")
        self.assertIn("exit code 4", self.sweep(code=2))

    def test_setup_kwargs_and_package_function(self):
        self.write("pkg/__init__.py", "")
        self.write("pkg/k.py", "K = 100\n")
        self.write("pkg/chk.py", "from . import k\ndef load():\n    return {'k': k.K}\ndef check(ctx, x, y=0):\n    return ctx['k'] * x + y\n")
        self.sweep("--setup", "pkg/chk.py:load", "--kwargs", func="pkg/chk.py:check", grid='{"x": [1, 2], "y": 5}')
        self.assertEqual(self.results(), [105, 205])


class Resume(Case):
    def test_hard_kill_then_resume(self):
        self.write("chk.py", """
            import os, time
            def check(p):
                time.sleep(.25)
                open("ran_%d" % p["x"], "a").write("x")
                return p["x"] ** 2
            """)
        grid = json.dumps({"x": list(range(16))})
        proc = subprocess.Popen(self.cmd("fv_sweep.py", "run", "--func", "chk.py:check", "--grid", grid, "--workers", "2",
                                         "--name", "t"), cwd=self.dir, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        while len([f for f in os.listdir(self.dir) if f.startswith("ran_")]) < 9:
            time.sleep(.05)
        proc.kill()
        proc.wait()
        time.sleep(1)  # workers must notice and stop
        ran = len([f for f in os.listdir(self.dir) if f.startswith("ran_")])
        self.assertLess(ran, 14)
        text = self.sweep(grid=grid)
        cached = 16 - int(text.split(" executed")[0].split("\n")[-1])
        self.assertGreaterEqual(cached, 2)
        self.assertLess(cached, 14)
        self.assertEqual(self.results(), [x * x for x in range(16)])
        self.assertIn("COVERAGE: FULL", text)
        self.assertIn("finished: FULL", self.call("fv_sweep.py", "status"))


    @unittest.skipIf(os.name == "nt", "POSIX signals")
    def test_sigterm_saves_and_resumes(self):
        self.write("chk.py", "import time\ndef check(p):\n    time.sleep(.3)\n    open('ran_%d' % p['x'], 'w').close()\n    return 1\n")
        grid = json.dumps({"x": list(range(12))})
        proc = subprocess.Popen(self.cmd("fv_sweep.py", "run", "--func", "chk.py:check", "--grid", grid, "--workers", "2",
                                         "--name", "t"), cwd=self.dir, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        while len([f for f in os.listdir(self.dir) if f.startswith("ran_")]) < 4:
            time.sleep(.05)
        proc.send_signal(signal.SIGTERM)
        err = proc.communicate(timeout=30)[1].decode()
        self.assertEqual(proc.returncode, 130, err)
        self.assertIn("the same command resumes", err)
        self.assertIn("interrupted", self.call("fv_sweep.py", "status"))
        text = self.sweep(grid=grid)
        self.assertNotIn("12 executed", text)
        self.assertIn("COVERAGE: FULL", text)


class Tips(Case):
    def run_split(self, *args):
        r = subprocess.run(self.cmd("fv_sweep.py", *args), cwd=self.dir, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=90)
        self.assertEqual(r.returncode, 0, r.stderr)
        return r.stdout, r.stderr

    def test_once_on_stderr_and_on_request(self):
        self.write("chk.py", "def check(p):\n    return 1\n")
        args = ("run", "--func", "chk.py:check", "--grid", '{"x": [1]}', "--workers", "1")
        out, err = self.run_split(*args)
        self.assertNotIn("tips", out)
        self.assertIn("--sample 5", err)
        self.assertEqual(self.run_split(*args)[1], "")
        self.assertIn("--sample 5", self.run_split("tips")[0])

    def test_quiet_if_it_cannot_be_remembered(self):
        self.write("chk.py", "def check(p):\n    return 1\n")
        os.makedirs(self.path(".fastverify/tips-shown"))
        self.assertEqual(self.run_split("run", "--func", "chk.py:check", "--grid", '{"x": [1]}')[1], "")


class Staging(Case):
    def setUp(self):
        super().setUp()
        self.grid = json.dumps({"x": list(range(20))})
        self.write("chk.py", """
            def check(p):
                return {"score": p["x"], "trades": 50}
            """)

    def test_screen_is_labelled_partial_and_audited(self):
        self.write("scr.py", "def screen(p):\n    return {'pass': p['x'] >= 10}\n")
        text = self.sweep("--screen", "scr.py:screen", "--accept", "score >= 10", "--rank", "score", "--top", "1", grid=self.grid)
        self.assertIn("COVERAGE: PARTIAL - 15 of 20", text)
        self.assertIn("5 rejected by the screen only", text)
        self.assertIn("0 of 5 randomly re-checked rejects", text)
        self.assertIn('  19  {"x": 19}', text)
        self.sweep("--screen", "scr.py:screen", "--require-full", grid=self.grid, code=3)
        # the full run afterwards reuses the full-stage results and completes coverage
        text = self.sweep("--accept", "score >= 10", grid=self.grid)
        self.assertIn("COVERAGE: FULL", text)
        self.assertRan(text, 5, 15)

    def test_bad_screen_is_exposed(self):
        self.write("scr.py", "def screen(p):\n    return p['x'] < 5\n")
        text = self.sweep("--screen", "scr.py:screen", "--accept", "score >= 10", "--audit", "15", grid=self.grid)
        self.assertIn("10 of 15 randomly re-checked rejects would have passed", text)
        self.assertIn("COVERAGE: FULL", text)  # auditing every reject is full coverage

    def test_broken_screen_fails_open(self):
        self.write("scr.py", "def screen(p):\n    return 1 / 0\n")
        text = self.sweep("--screen", "scr.py:screen", grid=self.grid)
        self.assertIn("COVERAGE: FULL", text)
        self.assertIn("20 screens failed to run", text)

    def test_sample_is_partial(self):
        self.assertIn("PARTIAL - 6 of 20", self.sweep("--sample", "6", grid=self.grid))

    def test_stop_on_fail(self):
        text = self.sweep("--accept", "score != 15", "--stop-on-fail", grid=self.grid, code=1)
        self.assertIn('FAIL - stopped at {"x": 15}', text)
        text = self.sweep("--accept", "score != 15", "--stop-on-fail", "--no-cache", "--workers", "1", grid=self.grid, code=1)
        self.assertRan(text, 1, 0)  # last failure runs first
        text = self.sweep("--accept", "score >= 0", "--stop-on-fail", grid=self.grid)
        self.assertIn("VERDICT (every set must pass): PASS", text)

    def test_user_errors(self):
        self.assertIn("grid is empty", self.sweep(grid="[]", code=2))
        self.assertIn("--accept uses 'nope'", self.sweep("--accept", "nope > 1", code=2))
        self.assertIn("no function", self.sweep(func="chk.py:nope", code=2))
        self.assertIn("no such file", self.sweep(func="gone.py:f", code=2))
        self.assertIn("does not exist", self.sweep("--data", "gone.csv", code=2))


if __name__ == "__main__":
    unittest.main()

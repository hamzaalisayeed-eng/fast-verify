import importlib.util
import json
import os
import signal
import unittest

from helper import Case

HAS_NUMPY = importlib.util.find_spec("numpy") is not None


class Files(Case):
    def cmp(self, a, b, *args, code, ext="json"):
        self.write("a." + ext, a if isinstance(a, str) else json.dumps(a))
        self.write("b." + ext, b if isinstance(b, str) else json.dumps(b))
        return self.call("fv_compare.py", "files", "a." + ext, "b." + ext, *args, code=code)

    def test_equal_within_tolerance(self):
        a = {"pnl": [1.0, 2.5, float("nan")], "n": 3, "ok": True}
        b = {"pnl": [1.0 + 1e-13, 2.5, float("nan")], "n": 3, "ok": True}
        text = self.cmp(a, b, code=0)
        self.assertIn("EQUIVALENT", text)
        self.assertIn("1 positions were NaN on both sides", text)
        self.assertIn("DIFFERENT", self.cmp(a, b, "--exact", code=1))

    def test_differences_are_caught(self):
        base = {"pnl": [1.0, 2.0], "trades": 3, "ok": True, "side": "buy"}
        for change in ({"pnl": [1.0, 2.0001]}, {"pnl": [1.0]}, {"trades": 4}, {"ok": False}, {"side": "sell"},
                       {"pnl": [1.0, float("nan")]}, {"pnl": [1.0, float("inf")]}, {"extra": 1}, {"ok": 1}, {"pnl": None}):
            with self.subTest(change=change):
                self.assertIn("DIFFERENT", self.cmp(base, dict(base, **change), code=1))

    def test_no_proof_from_nothing(self):
        self.assertIn("INCONCLUSIVE", self.cmp([], [], code=2))
        self.assertIn("INCONCLUSIVE", self.cmp([0, 0, 0], [0, 0, 0], code=2))

    def test_csv_key_and_field_tolerance(self):
        a, b = "id,v\n1,2.0\n2,3.0\n", "id,v\n2,3.001\n1,2.0\n"
        self.cmp(a, b, code=1, ext="csv")
        self.cmp(a, b, "--key", "id", code=1, ext="csv")
        self.cmp(a, b, "--key", "id", "--tol", "v=1e-3", code=0, ext="csv")
        self.assertIn("not unique", self.cmp("id,v\n1,2\n1,3\n", b, "--key", "id", code=2, ext="csv"))

    def test_functions(self):
        self.write("s.py", """
            def slow(p):
                p["xs"].append(1)
                return [sum(p["xs"][:i]) for i in range(len(p["xs"]))]
            def fast(p):
                out, total = [], 0
                for x in p["xs"] + [1]:
                    out.append(total); total += x
                return out
            def wrong(p):
                return slow({"xs": p["xs"][:3]})
            """)
        self.write("c.json", '[{"xs": [1, 2, 3, 4, 5]}, {"xs": []}]')
        self.assertIn("speedup", self.call("fv_compare.py", "funcs", "--slow", "s.py:slow", "--fast", "s.py:fast", "--cases", "c.json"))
        self.assertIn("length", self.call("fv_compare.py", "funcs", "--slow", "s.py:slow", "--fast", "s.py:wrong", "--cases", "c.json", code=1))

    @unittest.skipUnless(HAS_NUMPY, "numpy not installed")
    def test_numpy(self):
        self.write("s.py", """
            import numpy as np
            def a(p):
                x = np.arange(1000.0); x[3] = np.nan; return {"x": x, "n": np.int64(4)}
            def b(p):
                x = a(p)["x"] * (1 + 1e-13); return {"x": x, "n": 4}
            def c(p):
                x = a(p)["x"]; x[[7, 500]] += .01; x[3] = 0; return {"x": x, "n": 4}
            def d(p):
                return {"x": a(p)["x"][1:], "n": 4}
            """)
        self.write("c.json", "[{}]")
        go = lambda f, code: self.call("fv_compare.py", "funcs", "--slow", "s.py:a", "--fast", "s.py:" + f, "--cases", "c.json", code=code)  # noqa: E731
        go("b", 0)
        self.assertIn("first of 3 in this array", go("c", 1))
        self.assertIn("shape", go("d", 1))


class Hotspots(Case):
    def setUp(self):
        super().setUp()
        self.write("job.py", """
            import sys, time
            def windows(xs, n):
                out = []
                for i in range(n, len(xs)):
                    out.append(sum(xs[i - n:i]))
                return out
            def main():
                print("lots of output")
                return windows(list(range(int(sys.argv[1]))), 200)
            if __name__ == "__main__":
                main()
            """)

    def test_script_summary(self):
        text = self.call("fv_hotspots.py", "job.py", "20000")
        self.assertIn("windows", text)
        self.assertIn("slices rebuilt in a loop", text)
        self.assertNotIn("lots of output", text)
        self.assertLess(len(text.splitlines()), 35)

    def test_max_seconds(self):
        self.assertIn("PARTIAL PROFILE", self.call("fv_hotspots.py", "--max-seconds", "1", "job.py", "9000000"))

    def test_max_seconds_interrupts_a_wait(self):
        self.write("wait.py", "import time\nfor _ in range(300):\n    time.sleep(.1)\n")
        self.assertIn("PARTIAL PROFILE", self.call("fv_hotspots.py", "--max-seconds", "1", "wait.py"))

    @unittest.skipIf(os.name == "nt", "POSIX signals")
    def test_max_seconds_when_sigint_is_ignored_and_one_long_sleep(self):
        self.write("wait.py", "import time\ntime.sleep(80)\n")
        self.addCleanup(signal.signal, signal.SIGINT, signal.signal(signal.SIGINT, signal.SIG_IGN))
        self.assertIn("PARTIAL PROFILE", self.call("fv_hotspots.py", "--max-seconds", "1", "wait.py"))

    def test_func_and_errors(self):
        self.write("f.py", "def f(p):\n    return sum(i * i for i in range(p['n']))\n")
        self.assertIn("f.py", self.call("fv_hotspots.py", "--func", "f.py:f", "--params", '{"n": 300000}'))
        self.write("bad.py", "raise RuntimeError('x')\n")
        self.assertIn("the program failed", self.call("fv_hotspots.py", "bad.py", code=1))
        self.assertIn("no such script", self.call("fv_hotspots.py", "gone.py", code=2))


if __name__ == "__main__":
    unittest.main()

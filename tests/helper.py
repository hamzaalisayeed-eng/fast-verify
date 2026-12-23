import json
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest

SCRIPTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "skills", "fast-verify", "scripts")


class Case(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="fv test é ")  # space and non-ASCII on purpose
        self.dir = self.tmp.name
        self.addCleanup(self.tmp.cleanup)

    def path(self, name):
        return os.path.join(self.dir, name)

    def write(self, name, text):
        os.makedirs(os.path.dirname(self.path(name)), exist_ok=True)
        with open(self.path(name), "w", encoding="utf-8") as f:
            f.write(textwrap.dedent(text))

    def read(self, name):
        with open(self.path(name), encoding="utf-8") as f:
            return f.read()

    def cmd(self, script, *args):
        return [sys.executable, os.path.join(SCRIPTS, script), *args]

    def call(self, script, *args, env=None, code=0):
        r = subprocess.run(self.cmd(script, *args), cwd=self.dir, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=90, env=dict(os.environ, **(env or {})))
        if code is not None:
            self.assertEqual(r.returncode, code, r.stdout + r.stderr)
        return r.stdout + r.stderr

    def sweep(self, *args, grid='{"x": [1, 2, 3, 4]}', func="chk.py:check", **kw):
        return self.call("fv_sweep.py", "run", "--func", func, "--grid", grid, "--workers", "2", "--name", "t", *args, **kw)

    def rows(self):
        return [json.loads(x) for x in self.read(".fastverify/runs/t/results.jsonl").splitlines()]

    def results(self):
        return [r["result"] for r in self.rows()]

    def assertRan(self, text, executed, cached):
        self.assertIn("%d executed, %d from cache" % (executed, cached), text)

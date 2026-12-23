"""What must and must not invalidate the cache."""
import os
import subprocess
import sys
import unittest

from helper import Case


class Invalidation(Case):
    def setUp(self):
        super().setUp()
        self.write("chk.py", """
            import json
            from lib.helper import scale
            def check(p):
                return {"v": scale(p["x"])}
            """)
        self.write("lib/__init__.py", "")
        self.write("lib/helper.py", "from .deep import K\ndef scale(x):\n    return x * K\n")
        self.write("lib/deep.py", "K = 10\n")
        self.assertRan(self.sweep(), 4, 0)

    def test_reuse_and_new_params(self):
        self.assertRan(self.sweep(), 0, 4)
        self.assertEqual([r["v"] for r in self.results()], [10, 20, 30, 40])
        self.assertRan(self.sweep(grid='{"x": [2, 3, 9]}'), 1, 2)

    def test_transitive_code_change(self):
        self.write("lib/deep.py", "K = 11\n")
        self.assertRan(self.sweep(), 4, 0)
        self.assertEqual([r["v"] for r in self.results()], [11, 22, 33, 44])

    def test_stale_bytecode_is_not_trusted(self):
        old = os.stat(self.path("lib/deep.py"))
        subprocess.run([sys.executable, "-c", "import lib.deep"], cwd=self.dir, check=True)  # writes the .pyc
        self.write("lib/deep.py", "K = 12\n")
        os.utime(self.path("lib/deep.py"), ns=(old.st_atime_ns, old.st_mtime_ns))
        self.assertRan(self.sweep(), 4, 0)
        self.assertEqual([r["v"] for r in self.results()], [12, 24, 36, 48])

    def test_comments_do_not_invalidate(self):
        self.write("lib/deep.py", "# explained\n\nK   =  10  # ten\n")
        self.assertRan(self.sweep(), 0, 4)

    def test_env_salt_seed_threads(self):
        self.assertRan(self.sweep("--salt", "b"), 4, 0)
        self.assertRan(self.sweep("--seed", "5"), 4, 0)
        self.assertRan(self.sweep("--threads", "2"), 4, 0)
        self.assertRan(self.sweep("--env", "FV_T", env={"FV_T": "1"}), 4, 0)
        self.assertRan(self.sweep("--env", "FV_T", env={"FV_T": "1"}), 0, 4)
        self.assertRan(self.sweep("--env", "FV_T", env={"FV_T": "2"}), 4, 0)

    def test_library_version(self):
        site = self.path("site")
        self.write("site/fvdep.py", "")
        self.write("site/fvdep-1.0.dist-info/METADATA", "Metadata-Version: 2.1\nName: fvdep\nVersion: 1.0\nRequires-Dist: fvsub\n")
        self.write("site/fvdep-1.0.dist-info/top_level.txt", "fvdep\n")
        self.write("site/fvsub-1.0.dist-info/METADATA", "Metadata-Version: 2.1\nName: fvsub\nVersion: 1.0\n")
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "skills", "fast-verify", "scripts"))
        import fv_core
        sys.path.insert(0, site)
        self.addCleanup(sys.path.remove, site)
        self.assertEqual(fv_core.library_versions({"fvdep", "json"}), ({"fvdep": "1.0", "fvsub": "1.0"}, []))


class DataAndTracking(Case):
    def test_data_change_and_undeclared_read(self):
        self.write("d.txt", "5")
        self.write("chk.py", "def check(p):\n    return p['x'] * int(open('d.txt').read())\n")
        text = self.sweep()  # not declared: must warn and must not be reused
        self.assertIn("NOT CACHED", text)
        self.assertIn("d.txt", text)
        self.assertRan(self.sweep(), 4, 0)
        self.assertRan(self.sweep("--data", "d.txt"), 4, 0)
        self.assertRan(self.sweep("--data", "d.txt"), 0, 4)
        self.write("d.txt", "7")
        self.assertRan(self.sweep("--data", "d.txt"), 4, 0)
        self.assertEqual(self.results(), [7, 14, 21, 28])

    def test_same_named_files_outside_the_project(self):
        self.write("proj/chk.py", """
            def check(p):
                with open("../a/v.txt") as a, open("../b/v.txt") as b:
                    return a.read() + b.read()
            """)
        args = ("run", "--func", "proj/chk.py:check", "--root", "proj", "--grid", '[{"x": 1}]', "--workers", "1",
                "--data", "a/v.txt", "--data", "b/v.txt", "--name", "t")
        self.write("proj/chk.py", self.read("proj/chk.py").replace("../", ""))
        for a, b in (("1", "2"), ("2", "1")):  # swapping contents must not look unchanged
            self.write("a/v.txt", a)
            self.write("b/v.txt", b)
            self.assertRan(self.call("fv_sweep.py", *args), 1, 0)
            self.assertEqual(self.results(), [a + b])

    def test_data_named_through_a_link_or_other_case(self):
        self.write("real/d.txt", "5")
        try:
            os.symlink(self.path("real"), self.path("link"), target_is_directory=True)
            name = "link/d.txt"
        except OSError:
            name = "real/d.txt"  # Windows without the symlink privilege
        if os.path.exists(self.path("REAL")):
            name = name.replace("d.txt", "D.TXT")
        self.write("chk.py", "def check(p):\n    with open(%r) as f:\n        return f.read()\n" % name)
        self.assertNotIn("NOT CACHED", self.sweep("--data", "real/d.txt"))
        self.assertRan(self.sweep("--data", "real/d.txt"), 0, 4)

    def test_dynamic_import_is_noticed(self):
        self.write("plug_a.py", "K = 3\n")
        self.write("chk.py", "import importlib\ndef check(p):\n    return p['x'] * importlib.import_module('plug' + '_a').K\n")
        self.assertIn("plug_a.py", self.sweep())
        self.assertRan(self.sweep(), 4, 0)
        self.assertRan(self.sweep("--data", "plug_a.py"), 4, 0)
        self.assertRan(self.sweep("--data", "plug_a.py"), 0, 4)

    def test_script_read_as_data_is_noticed(self):
        self.write("conf.py", "K = 3\n")
        self.write("chk.py", "import runpy\ndef check(p):\n    return p['x'] * runpy.run_path('conf.py')['K']\n")
        self.assertIn("conf.py", self.sweep())

    def test_own_output_files_are_not_inputs(self):
        self.write("chk.py", """
            def check(p):
                name = "o%d.txt" % p["x"]
                with open(name, "w") as f: f.write("1")
                with open(name) as f: return int(f.read())
            """)
        self.sweep()
        self.assertRan(self.sweep(), 0, 4)

    def test_file_changed_during_run(self):
        self.write("d.txt", "5")
        self.write("chk.py", """
            import time
            def check(p):
                if p["x"] == 2:
                    time.sleep(.3)
                    with open("d.txt", "w") as f: f.write("66")
                return p["x"]
            """)
        self.assertIn("tracked files changed", self.sweep("--data", "d.txt", code=2))

    def test_recheck_finds_hidden_state(self):
        self.write("chk.py", "import time\ndef check(p):\n    return time.time_ns()\n")
        self.sweep()
        self.assertRan(self.sweep(), 0, 4)
        self.assertIn("RECHECK FAILED", self.sweep("--recheck", "2", code=2))
        self.assertRan(self.sweep(), 4, 0)

    def test_recheck_passes_and_seeding_ignores_worker_count(self):
        self.write("chk.py", "import random\ndef check(p):\n    return random.random()\n")
        self.sweep()
        first = self.results()
        self.assertEqual(len(set(first)), 4)
        self.assertIn("re-executed and identical", self.sweep("--recheck", "3"))
        self.sweep("--no-cache", "--workers", "1")
        self.assertEqual(self.results(), first)

    def test_explain_and_clear(self):
        self.write("chk.py", "def check(p):\n    return 1\n")
        self.assertIn("chk.py", self.call("fv_sweep.py", "explain", "--func", "chk.py:check"))
        self.sweep()
        self.call("fv_sweep.py", "clear")
        self.assertRan(self.sweep(), 4, 0)


if __name__ == "__main__":
    unittest.main()

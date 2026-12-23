"""Worker process for fv_sweep. Not meant to be run by hand.

Speaks JSON lines over its original stdin/stdout. User code gets a null stdin and a log file for
output, so prints can neither corrupt the protocol nor flood the caller. An audit hook notes files,
modules, network and subprocesses the task used that are not part of the cache key.
"""
import fnmatch
import json
import os
import queue
import random
import signal
import subprocess
import sys
import threading
import time
import traceback

# fv_core is imported at the bottom, only when this file is the worker itself: multiprocessing children
# started by a check re-import this module, and must not need our folder on their path.

SYSTEM_DIRS = ("/proc/", "/sys/", "/etc/", "/usr/share/", "/usr/lib/", "/usr/lib64/",
               "/private/etc/", "/private/var/db/", "/System/", "/Library/Fonts/", "/Library/Frameworks/")
HARMLESS = {"uname", "ldconfig"}  # started by the platform and ctypes modules on POSIX


class Watcher:
    """Collects inputs that the cache key does not cover."""

    def __init__(self, tracked, ignore):
        self.tracked, self.ignore, self.tracked_ids = set(tracked), ignore, set()
        for path in tracked:
            self.tracked_ids.add(self._id(path))
        self.python = core.canon(sys.executable)
        self.reads, self.writes, self.other = set(), set(), set()
        self.libs = core.library_dirs()
        self.untracked, self.checked, self.modules, self.module_count = set(), set(), set(), 0
        self.windir = core.canon(os.environ["SystemRoot"]) + os.sep if "SystemRoot" in os.environ else None

    @staticmethod
    def _id(path):
        """Identity on disk, so Prices.csv and prices.csv match on case-insensitive macOS volumes."""
        try:
            s = os.stat(path)
            return (s.st_dev, s.st_ino) if s.st_ino else path
        except OSError:
            return path

    def hook(self, event, args):
        try:
            if event == "open":
                path, mode, flags = args
                if isinstance(path, (str, bytes)):
                    writing = (mode is None and flags & 3 == os.O_WRONLY) or \
                              (mode and "+" not in mode and mode[0] in "wax")
                    (self.writes if writing else self.reads).add(os.path.abspath(os.fsdecode(path)))
            elif event == "sqlite3.connect":
                if isinstance(args[0], (str, bytes)) and args[0] not in (":memory:", ""):
                    self.reads.add(os.path.abspath(os.fsdecode(args[0])))
            elif event == "socket.connect":
                addr = args[1]
                host = addr[0] if isinstance(addr, tuple) else "::1"  # a Unix socket is local
                if host not in ("127.0.0.1", "::1"):
                    self.other.add("network:%s" % host)
            elif event == "subprocess.Popen":
                name = os.path.basename(str(args[0] or args[1]))
                if name not in HARMLESS:
                    self.other.add("subprocess:%s" % name)
        except Exception:
            pass

    def _flag(self, path, code):
        real = core.canon(path)
        if real in self.tracked or real == self.python or "__pycache__" in real \
                or core.in_library(path, self.libs) or self._id(path) in self.tracked_ids:
            return
        if os.path.dirname(real) == core.canon(core.SCRIPT_DIR):
            return
        if not code and (real.endswith((".pyc", ".pyd", ".so", ".dll"))
                         or real.startswith(SYSTEM_DIRS)
                         or (self.windir and real.startswith(self.windir))
                         or not os.path.isfile(real)):
            return
        self.untracked.add(path)

    def collect(self):
        for path in list(self.reads - self.checked - self.writes):
            self.checked.add(path)
            self._flag(path, code=False)
        if len(sys.modules) != self.module_count:
            for name, module in list(sys.modules.items()):
                path = getattr(module, "__file__", None)
                if name != "__main__" and isinstance(path, str) and path not in self.modules:
                    self.modules.add(path)
                    self._flag(path, code=True)
            self.module_count = len(sys.modules)
        found = self.untracked | self.other
        return sorted(p for p in found
                      if not any(fnmatch.fnmatch(p.replace("\\", "/"), g) for g in self.ignore))


def peak_mb():
    try:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            class Counters(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + \
                    [(n, ctypes.c_size_t) for n in ("peak", "ws", "a", "b", "c", "d", "e", "f")]
            info = Counters()
            info.cb = ctypes.sizeof(info)
            k32 = ctypes.WinDLL("kernel32")
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            fn = k32.K32GetProcessMemoryInfo
            fn.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
            return info.peak / 1048576 if fn(k32.GetCurrentProcess(), ctypes.byref(info), info.cb) else 0
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak / (1048576 if sys.platform == "darwin" else 1024)
    except Exception:
        return 0


def jsonable(value):
    """numpy scalars/arrays and similar, without importing numpy."""
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "to_dict"):
        return value.to_dict()
    raise TypeError("result contains %s, which is not JSON-serialisable; return numbers, strings, "
                    "lists or dicts (write large arrays to a file)" % type(value).__name__)


def seed_everything(seed, params_json):
    value = int(core.sha(("%s|%s" % (seed, params_json)).encode())[:8], 16)
    os.environ["FV_SEED"] = str(value)
    random.seed(value)
    np = sys.modules.get("numpy")
    if np is not None:
        np.random.seed(value)


def die_with_children():
    """The parent is gone: end this process and anything the check started."""
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(os.getpid())], stdin=subprocess.DEVNULL,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=20)
        elif os.getpgrp() == os.getpid():  # the parent made this worker a group leader
            os.killpg(os.getpid(), signal.SIGKILL)
    except (OSError, subprocess.SubprocessError):
        pass
    os._exit(3)


def main():
    rx = os.fdopen(os.dup(0), "r", encoding="utf-8", newline="\n")
    tx = os.fdopen(os.dup(1), "w", encoding="utf-8", newline="\n")
    if hasattr(os, "register_at_fork"):
        def detach():
            # A forked child holding these pipes would hide a crash of this worker from the parent.
            fd = os.open(os.devnull, os.O_RDWR)
            os.dup2(fd, rx.fileno(), inheritable=False)
            os.dup2(fd, tx.fileno(), inheritable=False)
            os.close(fd)
        os.register_at_fork(after_in_child=detach)
    null = os.open(os.devnull, os.O_RDONLY)
    os.dup2(null, 0)
    os.dup2(2, 1)  # the parent points stderr at the log file
    core.utf8_console()
    import faulthandler
    faulthandler.enable()

    def send(**msg):
        tx.write(json.dumps(msg) + "\n")
        tx.flush()

    inbox = queue.Queue()

    def reader():
        # EOF means the parent is gone (even if it was killed), so stop mid-task.
        for line in rx:
            inbox.put(json.loads(line))
        die_with_children()

    cfg = json.loads(rx.readline())
    threading.Thread(target=reader, daemon=True).start()
    while core.SCRIPT_DIR in sys.path:
        sys.path.remove(core.SCRIPT_DIR)
    watch = Watcher(cfg["tracked"], cfg["ignore"])
    sys.addaudithook(watch.hook)
    try:
        func = core.load_function(cfg["func"], cfg["paths"])
        seed_everything(cfg["seed"], "setup")
        ctx = [core.load_function(cfg["setup"], cfg["paths"])()] if cfg["setup"] else []
    except BaseException:
        send(t="init_error", err=traceback.format_exc())
        return
    send(t="ready")

    while True:
        task = inbox.get()
        if task.get("t") == "stop":
            return
        params = task["params"]
        seed_everything(cfg["seed"], core.canonical_json(params))
        start = time.perf_counter()
        try:
            value = func(*ctx, **params) if cfg["kwargs"] else func(params, *ctx)
            elapsed = time.perf_counter() - start
            msg = {"ok": True, "result": json.dumps(value, default=jsonable)}
        except KeyboardInterrupt:
            raise
        except BaseException as exc:  # SystemExit included: one task must not end the sweep
            elapsed = time.perf_counter() - start
            frames = [f for f in traceback.extract_tb(exc.__traceback__)
                      if os.path.dirname(os.path.abspath(f.filename)) != core.SCRIPT_DIR]
            where = " at %s:%s" % (os.path.basename(frames[-1].filename), frames[-1].lineno) if frames else ""
            traceback.print_exc()
            msg = {"ok": False, "err": "%s: %s%s" % (type(exc).__name__, str(exc)[:300], where)}
        sys.stdout.flush()
        send(t="done", id=task["id"], elapsed=elapsed, untracked=watch.collect(), peak=peak_mb(), **msg)


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import fv_core as core
    main()

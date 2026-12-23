"""Shared helpers for fast-verify: loading user functions and fingerprinting what they depend on.

Standard library only, Python 3.9+.
"""
import ast
import glob
import hashlib
import importlib
import importlib.machinery
import importlib.util
import json
import os
import platform
import re
import site
import sys
import sysconfig

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
KEY_SCHEMA = 1  # bump when the meaning of a cache key changes


class ConfigError(Exception):
    """A problem the user can fix; printed without a traceback."""


def utf8_console():
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def canon(path):
    return os.path.normcase(os.path.realpath(path))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical_json(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# --------------------------------------------------------------------------- functions

def parse_ref(ref):
    """'path/to/file.py:func' -> (absolute path, func). Splits on the last colon (C:\\ is safe)."""
    path, sep, name = ref.rpartition(":")
    if not sep or not path or not name.isidentifier():
        raise ConfigError("expected FILE.py:function, got %r" % ref)
    path = os.path.abspath(path)
    if not os.path.isfile(path):
        raise ConfigError("no such file: %s" % path)
    return path, name


def module_location(path):
    """(directory to put on sys.path, dotted module name); walks up through __init__.py packages."""
    folder, base = os.path.split(os.path.abspath(path))
    parts = [os.path.splitext(base)[0]]
    while os.path.isfile(os.path.join(folder, "__init__.py")):
        folder, pkg = os.path.split(folder)
        parts.insert(0, pkg)
    return folder, ".".join(parts)


def bypass_stale_bytecode():
    """Compile project modules from source instead of trusting __pycache__.

    Python considers a .pyc current if the source has the same size and the same mtime in whole
    seconds. An edit such as K=10 -> K=11 straight after a run can therefore execute the old code,
    which would be stored under the new code's key.
    """
    loader = importlib.machinery.SourceFileLoader
    if getattr(loader, "_fv_patched", False):
        return
    libs, original = library_dirs(), loader.get_code

    def get_code(self, fullname):
        path = self.get_filename(fullname)
        if in_library(path, libs):
            return original(self, fullname)
        return self.source_to_code(self.get_data(path), path)
    loader.get_code, loader._fv_patched = get_code, True


def load_function(ref, extra_paths=()):
    bypass_stale_bytecode()
    path, name = parse_ref(ref)
    top, modname = module_location(path)
    for entry in list(extra_paths) + [top]:
        if entry in sys.path:
            sys.path.remove(entry)
        sys.path.insert(0, entry)
    module = importlib.import_module(modname)
    loaded = getattr(module, "__file__", None)
    if not loaded or canon(loaded) != canon(path):
        raise ConfigError("importing %r gave %s instead of %s; rename the file, its name clashes"
                          % (modname, loaded, path))
    func = getattr(module, name, None)
    if not callable(func):
        raise ConfigError("%s has no function %r" % (path, name))
    return func


# --------------------------------------------------------------------------- static dependencies

def library_dirs():
    dirs = {sysconfig.get_path(k) for k in ("stdlib", "platstdlib", "purelib", "platlib")}
    try:
        dirs.update(site.getsitepackages())
        dirs.add(site.getusersitepackages())
    except AttributeError:
        pass
    dirs.add(os.path.join(sys.base_prefix, "DLLs"))
    dirs = [d for d in dirs if d]
    return tuple({canon(d) + os.sep for d in dirs} | {os.path.normcase(os.path.abspath(d)) + os.sep for d in dirs})


def in_library(path, libs):
    """True for installed packages, also when site-packages holds symlinks (Homebrew, uv, Nix)."""
    return canon(path).startswith(libs) or os.path.normcase(os.path.abspath(path)).startswith(libs)


def _find_module(parts, search):
    """Files for a dotted module (package __init__ files included), or [] if not first-party."""
    for root in search:
        files, folder = [], root
        for i, part in enumerate(parts):
            pkg = os.path.join(folder, part)
            init = os.path.join(pkg, "__init__.py")
            if os.path.isfile(init):
                files.append(init)
                folder = pkg
                continue
            if os.path.isfile(pkg + ".py"):
                files.append(pkg + ".py")
                break
            native = [f for ext in (".pyd", ".so")
                      for f in glob.glob(glob.escape(pkg) + "*" + ext)
                      if os.path.basename(f).split(".")[0] == part]
            if native:
                files.extend(native)
                break
            if os.path.isdir(pkg):  # namespace package
                folder = pkg
                continue
            break  # trailing names may be attributes, not modules
        if files:
            return files
    return []


def static_imports(entry_files, search):
    """Follow import statements from entry_files. Returns (first-party files, other top-level names)."""
    libs = library_dirs()
    search = [s for s in search if not (canon(s) + os.sep).startswith(libs)]
    seen, external, stack = {}, set(), [os.path.abspath(f) for f in entry_files]
    while stack:
        path = stack.pop()
        if canon(path) in seen:
            continue
        seen[canon(path)] = path
        if not path.endswith(".py"):
            continue
        try:
            with open(path, "rb") as f:
                tree = ast.parse(f.read())
        except (SyntaxError, ValueError):
            continue
        top, modname = module_location(path)
        package = modname.split(".")
        if os.path.basename(path) != "__init__.py":
            package = package[:-1]
        else:
            package = [p for p in package if p != "__init__"]
        for node in ast.walk(tree):
            wanted = []
            if isinstance(node, ast.Import):
                wanted = [a.name.split(".") for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = (node.module or "").split(".") if node.module else []
                if node.level:
                    base = package[:len(package) - (node.level - 1)] + base
                wanted = [base + [a.name] for a in node.names if a.name != "*"] or [base]
            for parts in wanted:
                if not parts:
                    continue
                found = _find_module(parts, [top] + search)
                if found:
                    stack.extend(found)
                else:
                    external.add(parts[0])
    return list(seen.values()), external


def library_versions(names):
    """Versions of imported third-party packages plus their declared dependencies."""
    from importlib import metadata
    stdlib = getattr(sys, "stdlib_module_names", ())
    try:
        dist_map = metadata.packages_distributions()  # 3.10+
    except AttributeError:
        dist_map = {}
    versions, unknown = {}, []
    stack = []
    for name in sorted(names):
        if name in stdlib or name in sys.builtin_module_names or name == "__future__":
            continue
        dists = dist_map.get(name) or [name]
        stack.extend((d, name) for d in dists)
    while stack:
        dist, origin = stack.pop()
        norm = re.sub(r"[-_.]+", "-", dist).lower()
        if norm in versions:
            continue
        try:
            info = metadata.distribution(dist)
        except Exception:
            if origin and (stdlib or importlib.util.find_spec(origin) is None):
                unknown.append(origin)
            continue
        versions[norm] = info.version
        for req in info.requires or []:
            if "extra ==" in req:
                continue
            m = re.match(r"[A-Za-z0-9][A-Za-z0-9._-]*", req)
            if m:
                stack.append((m.group(0), None))
    return versions, unknown


def expand_data(paths):
    files = []
    for p in paths:
        p = os.path.abspath(p)
        if os.path.isdir(p):
            for folder, dirs, names in os.walk(p):
                dirs[:] = sorted(d for d in dirs if d not in ("__pycache__", ".git", ".fastverify"))
                files.extend(os.path.join(folder, n) for n in sorted(names))
        elif os.path.isfile(p):
            files.append(p)
        else:
            raise ConfigError("tracked path does not exist: %s" % p)
    return files


def _code_sha(path):
    """Hash the syntax tree, so comments and formatting do not invalidate hours of results."""
    with open(path, "rb") as f:
        raw = f.read()
    if path.endswith(".py"):
        try:
            return sha(ast.dump(ast.parse(raw)).encode("utf-8", "surrogatepass"))
        except (SyntaxError, ValueError, RecursionError):
            pass
    return sha(raw)


def _stat_sig(path):
    s = os.stat(path)
    return (s.st_size, s.st_mtime_ns)


class Fingerprint:
    """Everything except the parameters that goes into a cache key."""

    def __init__(self, refs, data=(), root=None, env=(), salt="", threads=1, seed=0, options=None):
        self.root = os.path.abspath(root or os.getcwd())
        entries = [parse_ref(r) for r in refs if r]
        search = []
        for path, _ in entries:
            top = module_location(path)[0]
            if top not in search:
                search.append(top)
        if self.root not in search:
            search.append(self.root)
        self.paths = list(search)
        search += [os.path.abspath(p) for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
        code, external = static_imports([p for p, _ in entries], search)
        self.code_files = sorted(code)
        self.data_files = sorted(set(expand_data(data)))
        self.stats = {p: _stat_sig(p) for p in self.code_files + self.data_files}  # before hashing
        self.libs, self.unknown_libs = library_versions(external)
        self.parts = {
            "schema": KEY_SCHEMA,
            "functions": [[module_location(p)[1], n] for p, n in entries],
            "code": self._hashes(self.code_files, _code_sha),
            "data": self._hashes(self.data_files, file_sha),
            "libs": self.libs,
            "python": [platform.python_implementation(), platform.python_version(),
                       getattr(sys, "abiflags", ""), sys.platform, platform.machine()],
            "env": {k: os.environ.get(k) for k in env},
            "salt": salt, "threads": threads, "seed": seed, "options": options or {},
        }
        self.digest = sha(canonical_json(self.parts).encode())

    def _label(self, path):
        path = os.path.realpath(path)
        for base in self.paths:
            try:
                rel = os.path.relpath(path, os.path.realpath(base))
            except ValueError:  # other drive on Windows
                continue
            if not rel.startswith(".."):
                return rel.replace(os.sep, "/")
        return path  # in full: two outside files may share a name

    def _hashes(self, files, hasher):
        return sorted([self._label(p), hasher(p)] for p in files)

    def tracked(self):
        return [canon(p) for p in self.code_files + self.data_files]

    def changed_files(self, deep=False):
        out = []
        for p, sig in self.stats.items():
            try:
                if _stat_sig(p) != sig:
                    out.append(p)
            except OSError:
                out.append(p)
        if deep and not out:
            if self._hashes(self.code_files, _code_sha) != self.parts["code"]:
                out.append("(code content)")
            if self._hashes(self.data_files, file_sha) != self.parts["data"]:
                out.append("(data content)")
        return out

    def key(self, params):
        return sha((self.digest + canonical_json(params)).encode())

# Cache soundness

A wrong cache hit is worse than a slow run, so the design prefers recomputing over guessing.

## In the key

| Input | How |
|---|---|
| Parameters | canonical JSON; `1`, `1.0` and `true` are different |
| Code | syntax tree of the function's file, the setup file, and every project module reachable through import statements, including imports inside functions. Comments and formatting do not count |
| Data | SHA-256 of each `--data` file, or every file in a `--data` folder |
| Libraries | versions of imported third-party packages and their declared dependencies |
| Platform | Python version and implementation, OS, CPU architecture |
| Settings | `--seed`, `--threads`, `--env` values, `--salt`, calling style, `PYTHONHASHSEED` |

A change to one project file invalidates every function that imports it, even if the changed part is unused.
Splitting a large utilities module reduces that.

## Checked at run time

Workers install a Python audit hook. If a task opens a file, imports a project module, connects to another
host or starts a subprocess that the key does not cover, its result appears in the report but is not reused.
The report lists the inputs. Then either:

- `--data PATH` if it affects the result (this also accepts a `.py` file loaded dynamically);
- `--ignore-read 'GLOB'` if it does not, such as a font cache or log. Patterns match the printed text with `/`
  separators, e.g. `'*/fontlist*.json'` or `'subprocess:git*'`;
- `--allow-untracked` to cache anyway. This gives up the guarantee.

Project modules are compiled from source every time, not loaded from `__pycache__`. Python treats a `.pyc` as
current when the source has the same size and modification second, so a quick edit like `10` to `11` could
otherwise run the old code and store its result under the new key.

Tracked files are checked again before each save and rehashed at the end. If one changed mid-run, the sweep
stops and discards the affected results.

## Not seen

- Clock and dates. Pass the date as a parameter.
- Generators that are not seeded. `random` and `numpy.random` global state are seeded per task. For
  `np.random.default_rng()`, use `default_rng(int(os.environ["FV_SEED"]))`, which is set per task.
- Environment variables not named with `--env`.
- Files opened inside native libraries (DuckDB, Polars, pyarrow). Declare them with `--data`.
- Files read by child processes the check starts, including `multiprocessing` pools.
- Services on localhost, such as a database. Export a snapshot, or put its version in `--salt`.
- Editable installs outside the project are noticed as untracked modules; add their folder with `--data`.
- CPU model, GPU and drivers. Move a cache between machines only if you accept last-digit differences.

`--recheck N` is the general safeguard: it re-executes N random cached results and requires identical output.
On a mismatch it deletes them and exits 2.

## Failures

Only successful results are reused. Errors, crashes and timeouts are retried on the next run, because they may
come from memory pressure or a busy machine. `--skip-failed` keeps the stored failure instead.

Up to about half a second of finished results can be lost in a hard kill. Work in progress is always lost, so
prefer many tasks of seconds or minutes over a few of an hour.

The cache is `.fastverify/cache.sqlite`; the folder ignores itself in git. `fv_sweep.py clear` deletes it.

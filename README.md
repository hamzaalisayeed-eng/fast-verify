# fast-verify

A Claude Code skill for Python checks that take too long: strategy backtests, parameter sweeps, simulations,
data validation. It gets the same answer sooner, and proves it is the same answer.

When Claude verifies something with a slow script, the time usually goes to repeated work: data reloaded for every
run, everything recomputed after a one-line edit, an hour lost because run 180 of 200 crashed. fast-verify gives
Claude a working order (measure, avoid work, fail sooner, speed up one run, parallelise, run in the background)
and four small scripts that do the mechanical parts.

| Script | What it does |
|---|---|
| `fv_hotspots.py` | Profiles a script and prints a short ranked list with likely fixes. `--max-seconds` samples the start of an hours-long run |
| `fv_sweep.py` | Runs a function over many parameter sets: parallel, cached by content, resumable after a kill, with timeouts, crash isolation, screening and an ETA |
| `fv_compare.py` | Checks that a rewrite matches the original, with tolerances. Refuses to call an empty or constant comparison proof |
| `fv_doctor.py` | Checks that all of this works on your machine |

Python 3.9+, standard library only. No services, keys or telemetry. NumPy, pandas, numba and polars are used by your code
if you have them, never required.

## Measured example

`examples/backtest_demo` checks 72 strategy settings (moving-average, breakout and RSI, with stops and fees) on 80,000
synthetic bars. One run on a 20-thread Windows 11 PC, Python 3.14, 3 workers:

| | Time | Speedup |
|---|---|---|
| Original script | 39.25 s | 1x |
| Original check, unchanged, in the sweep runner | 17.29 s | 2.3x |
| Rewritten check, 1 worker | 3.26 s | 12x |
| Rewritten check, 3 workers | 2.01 s | 19.5x |
| Same command again, from cache | 0.86 s | 46x |

The rewritten version matched the original on all 288 result values with no floating-point difference at all on this machine. The demo also
plants a common lookahead bug (a breakout channel that includes the current bar), and the comparison reports it as different.

This baseline was written to have typical inefficiencies, so do not expect the same factor. Without touching
the check's code, the gain is parallelism plus never repeating finished work. Run it yourself (needs NumPy):

```bash
python examples/backtest_demo/run_demo.py 3
```

## Install

```bash
npx skills add hamzaalisayeed-eng/fast-verify
```

Or as a plugin, inside Claude Code:

```
/plugin marketplace add hamzaalisayeed-eng/fast-verify
/plugin install fast-verify@fast-verify
```

Or copy `skills/fast-verify` into `~/.claude/skills/` (all projects) or `.claude/skills/` (one project).

Then check it: `python <skill folder>/scripts/fv_doctor.py`

## Quick start

Ask Claude something like:

- "This backtest sweep takes two hours. Make it faster without changing the results."
- "Verify all these strategies, and make it resumable."
- "Why is `validate.py` so slow?"

Or use the scripts directly. Your check is a function that takes a dict and returns numbers:

```python
# strat.py
import numpy as np

def load():                      # once per worker
    return np.load("prices.npy", mmap_mode="r")

def evaluate(params, prices):    # once per parameter set
    ...
    return {"sharpe": 1.2, "trades": 48}
```

```bash
python fv_sweep.py run --func strat.py:evaluate --setup strat.py:load --data prices.npy \
  --grid '{"fast": [5, 10, 20], "slow": [50, 100, 200]}' --workers 4 --timeout 300 \
  --accept "sharpe > 1 and trades >= 30" --rank sharpe
```

In Windows PowerShell 5.1, put the grid in a file (`--grid grid.json`), since it strips inner quotes.

Run it again and finished sets come from the cache. Edit `strat.py`, or anything it imports, and they are recomputed.

## Best practices

**Use it when** a check takes minutes or hours, covers many parameter sets, or will be run again after small edits.
**Skip it when** the whole job takes under a minute and runs once; setting up a sweep would take longer.

### Prompts that work well

Say what counts as passing, and that the results must not change:

- "Sweep my breakout strategy in `strat.py` over lookbacks 10 to 100 and stops of 2, 4 and 6% on `data/spy.csv`. Accept only
  Sharpe above 1 with at least 30 trades. Time a small sample first, keep it resumable, and tell me how many sets you tried."
- "`validate.py` takes 90 minutes. Find out why, make it faster, and prove the output is identical to the old version."
- "All 60 strategies must pass the drawdown check. Stop at the first failure."
- "I changed the fee model. Re-verify everything it affects, and reuse what it does not."

### Optional setup

Nothing here is required. Install into the same Python that runs your project.

| Install | What it gives you | Windows | macOS / Linux |
|---|---|---|---|
| NumPy | Whole-array calculations, and one copy of the data shared between workers | `py -m pip install numpy` | `python3 -m pip install numpy` |
| numba | Compiles loops where each bar depends on the last, such as stops and position limits | `py -m pip install numba` | `python3 -m pip install numba` |
| Polars | Fast joins and group-bys on large tables | `py -m pip install polars` | `python3 -m pip install polars` |

On macOS and Linux, use `python3` in place of `python` in this README if `python` is not found. If pip reports an
"externally managed environment", create one for the project first: `python3 -m venv .venv && source .venv/bin/activate`.

### Habits that pay off

1. **Write the check as a function of a dict**, returning numbers, as in Quick start. It should not use globals that change,
   or today's date. That is what makes it safe to cache, run in parallel and compare.
2. **Declare every file it reads** with `--data`. If a file changes, the affected results are recomputed. An undeclared file is
   noticed, and those results are not reused.
3. **Start with `--sample 5`.** Mistakes show up in seconds, and you see roughly how long the full run will take.
4. **Choose workers by memory, not cores.** The sample's summary shows peak memory per worker. With 16 GB free and 3 GB each,
   use 4, not 16.
5. **Keep the slow version** until `fv_compare.py` prints `EQUIVALENT` on cases that include stops, gaps and runs with no trades.
6. **Add `--recheck 3`** before relying on results that came mostly from the cache.

### Common mistakes

- **Treating a screen as verification.** `--screen` finds promising candidates quickly. Before saying the rest are bad, or that
  everything passed, run again without it; finished sets are reused. See [Honest coverage](#honest-coverage).
- **Shortening the date range to save time**, then quoting the result as if it covered the full period.
- **Trusting the best of a large sweep.** Test the winner on data the sweep never used.
- **Editing the check while it runs.** The sweep notices and stops.
- **Loosening the tolerance until a comparison passes.** A difference larger than rounding usually means a bug.

## Why trust the cache

The key includes parameters, your code with every project module it imports, declared data files, library versions, the
Python version and the seed. Workers also watch for files, dynamic imports, network connections and subprocesses you did not
declare. Those results are shown, but not reused until you declare the input. `--recheck N` re-executes cached results to
confirm they still reproduce.

Some things cannot be detected, such as the clock, unseeded generators and files opened by native libraries like DuckDB.
[references/caching.md](skills/fast-verify/references/caching.md) has the full list.

## Honest coverage

Every sweep ends with a coverage line:

```
COVERAGE: FULL - all 200 parameter sets ran the full check
COVERAGE: PARTIAL - 45 of 200 completed the full check (155 rejected by the screen only). Not verified: the rest.
```

A cheap screen can skip poor candidates, but it is never presented as verification. By default five random rejects get the full
check anyway, to estimate how often the screen is wrong. Ranked output also states how many sets were tried, because the
best of many random strategies looks good by luck.

## Compared with other skills

These are good at what they aim for, and informed this one.

| | Focus | What fast-verify adds |
|---|---|---|
| [wshobson/agents](https://github.com/wshobson/agents) `python-performance-optimization` | Broad guide to profiling and optimisation patterns | Runnable tools, caching and resume, equivalence checks |
| [wshobson/agents](https://github.com/wshobson/agents) `backtesting-frameworks` | Building backtests and avoiding bias | Making existing backtests faster without adding bias |
| [wdm0006/python-skills](https://github.com/wdm0006/python-skills) `optimizing-python-performance` | Library performance, memray, pytest-benchmark in CI | The verification loop. For memory profiling or CI benchmarks, use theirs |
| [marketcalls/vectorbt-backtesting-skills](https://github.com/marketcalls/vectorbt-backtesting-skills) | Writing VectorBT strategies, with market data and fee models | Works with any Python check. For VectorBT, use theirs, and run its scripts through this |

## Troubleshooting

| Problem | Fix |
|---|---|
| `NOT CACHED: results used inputs outside the cache key` | Add the listed file with `--data`, or `--ignore-read 'GLOB'` if it cannot affect results |
| Everything reruns although nothing changed | Compare `fv_sweep.py explain` output between runs: a library upgrade, or a `--data` folder that your check writes into |
| Tasks end in `crash` | Often out of memory. Lower `--workers`; see peak memory in the summary and the worker log |
| `the check could not be loaded in a worker` | Run from the project folder or pass `--root`, and use the project's own Python |
| Parallel is no faster | Tasks are very short, or limited by memory or disk. Batch them, or vectorise across parameter sets |
| `tracked files changed while the sweep was running` | Do not edit the check during a run; start it again |
| Slow start on Windows | Antivirus scans each new process. More work per task helps |
| `loading the check took longer than --setup-timeout` | Raise it (default 600 seconds) |
| Profiler does not stop at `--max-seconds` | It can only interrupt between Python instructions, so a long native call finishes first |

## Limitations

- One machine; no cluster or GPU scheduling.
- Results must be JSON-serialisable. Write large arrays to files.
- The profiler covers the main thread, not child processes, and slows small Python calls, so shares are approximate.
- Watching for undeclared inputs is a safety net, not a sandbox, and does not see inside child processes your check starts. Workers run your code with your permissions.
- Up to about half a second of finished results can be lost in a hard kill, plus tasks in progress.
- Developed on Windows 11. The included GitHub workflow is set up to run the tests on Windows, macOS and Linux with Python 3.9 and 3.14. So far they have passed on Windows only; macOS and Linux runs are pending.

## Development

```bash
python -m unittest discover -s tests
```

## Uninstall

Delete the `fast-verify` skill folder, or run `/plugin uninstall fast-verify@fast-verify`. Then delete any `.fastverify` folders in
your projects; they hold only cached results and reports.

## Credits

Ideas were informed by the skills listed above; the text and code here are original. The last-failed-first ordering
follows pytest's. MIT licence.

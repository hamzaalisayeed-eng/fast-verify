---
name: fast-verify
description: Makes slow Python checks finish sooner and proves the answer did not change. Use when a verification, backtest, parameter sweep, strategy validation, simulation, data check or test script that Claude runs takes minutes or hours, times out, gets killed part-way, or is about to be re-run after a small edit; and when the user says a Python script is too slow, or asks to profile, cache, vectorise, parallelise or resume one.
---

# fast-verify

The goal is the same answer, sooner, with evidence that it is the same. A check that is fast because
it covers less, or because a rewrite changed the result, is worse than a slow one.

Scripts are in `scripts/` next to this file. They need only Python 3.9+; run them with the project's own
interpreter so its libraries are found (`python3` on macOS and Linux if `python` is missing). `--help` lists
every option.

The first sweep in a project prints a few tips on stderr. Pass them on to the user once, in your own words;
`fv_sweep.py tips` shows them again.

## Order of attack

Each step tends to pay more, and risk less, than the ones after it. Stop when the check is fast enough.

1. **Measure.** `python fv_hotspots.py --max-seconds 60 script.py args` prints a short ranked summary, even
   for an hours-long script. It also gives the most you could gain from fixing each function.
2. **Avoid work.** Load data once, drop duplicate runs, and reuse results whose inputs did not change.
   In a sweep where one line or one parameter moved, this often beats any rewrite.
3. **Fail sooner.** Run the cheapest check that can settle the question first.
4. **Make one run faster.** Better algorithm, then vectorise, then compile. See `references/speedups.md`.
5. **Parallelise** independent runs. See `references/parallel.md`, particularly on Windows.
6. **Run what is left in the background**, with results saved as they finish.

If the whole job takes under a minute or so and will not be repeated, just run it.

## Sweeps

Put the check in a function that takes a dict and returns numbers. Then:

```bash
python fv_sweep.py run --func strat.py:evaluate --setup strat.py:load --data prices.npy \
  --grid '{"fast": [5, 10, 20], "slow": [50, 100]}' --workers 4 --timeout 300 \
  --accept "sharpe > 1 and trades >= 30" --rank sharpe
```

`--setup` runs once per worker and its return value is passed as a second argument, so data is loaded once.
Every finished result is saved; after a kill, a crash or a usage limit, the same command continues.
A crash, exception or timeout costs only its own parameter set. The output is a short summary, and full rows
are in the `results.jsonl` it names. Read that file selectively rather than printing it.

For anything longer than a couple of minutes, start it with the Bash tool's `run_in_background` and wait for
the completion notice. `fv_sweep.py status` prints one line with an ETA if the user asks; polling it only
spends tokens. Run a few sets first with `--sample 5` to catch errors and estimate the total time.

Which early exit is honest depends on the question:

- *Do all of these pass?* `--stop-on-fail` ends at the first failure. One failure settles it, so nothing is lost.
- *Which of these are good?* `--screen cheap.py:screen` lets a cheap check drop poor candidates. This is a guess
  about the rest, so the run is labelled PARTIAL, and some rejects get the full check to measure how often the
  screen is wrong.

## What the cache does and does not know

The key covers parameters, the function's code and every project file it imports, `--data` contents, versions of
imported libraries, Python, seed and thread count. Undeclared files, dynamic imports, network access and
subprocesses are noticed at run time; those results are reported but never reused until declared.

It cannot see the clock, unseeded generators such as `np.random.default_rng()`, undeclared environment
variables, or files opened by native code (DuckDB, Polars, Arrow). Declare them with `--data`, `--env` or
`--salt`. `explain` prints what is covered, and `--recheck 3` re-executes three cached results and fails if they
differ. That is cheap insurance before relying on a mostly cached run. Details: `references/caching.md`.

## Proving a rewrite

Keep the original until the comparison passes:

```bash
python fv_compare.py funcs --slow old.py:evaluate --fast new.py:evaluate --cases cases.json
python fv_compare.py files before.jsonl after.jsonl --key params
```

Choose cases that reach the branches: empty input, NaN gaps, the shortest window, a stop being hit, no trades.
Compare detail (each trade, the equity curve) where possible, since two different paths can end on the same
total. Counts and dates should match exactly. Floats may differ around 1e-12 after reordering a sum; if a
result needs a much looser tolerance to pass, find out why before accepting it.

For trading strategies read `references/backtesting.md` first. Vectorising one is the easiest way to add
lookahead bias, and the bug usually makes results look better.

## Reporting

- Quote the COVERAGE line. "All 200 pass" needs `COVERAGE: FULL`. After a screen or sample, say how many had the
  full check, and run the rest (without `--screen` or `--sample`; finished work is reused) before claiming more.
- Do not reduce data, date range, parameter sets or precision to save time without saying so.
- State the before and after times as measured, and how equivalence was checked.
- When picking the best of many, give the number tried. The best of 400 random strategies looks good too.

## If something is wrong

`python fv_doctor.py` checks the interpreter, optional libraries, cache and workers. Worker output is in
`.fastverify/runs/<name>/logs/`. Exit codes for `run`: 0 finished, 1 something failed to run or the verdict is
FAIL, 2 bad setup or unsound results, 3 `--require-full` was not met, 130 interrupted.

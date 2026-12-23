# Making one run faster

Work from the profile. If a function is 20% of the time, removing it entirely gives 1.25x.

## Usual causes in checking scripts

| Pattern | Change |
|---|---|
| CSV parsed on every call | convert once to `.npy` or parquet; load in `--setup` |
| `df.iloc[i]` or `iterrows` in a loop | take columns out with `.to_numpy()` first; often 10-100x |
| Reading numpy elements one at a time in a Python loop | `.tolist()` first; list access is faster than array access |
| Window rebuilt at each step: `f(x[i-n:i])` | `sliding_window_view(x, n).f(axis=1)`, or a running total |
| Same indicator recomputed for every parameter set | compute once per distinct window, reuse across sets |
| `pd.concat` or `np.append` in a loop | collect in a list, join once |
| `x in some_list` in a loop | a set |
| Date strings parsed repeatedly | parse once, with an explicit format |
| Validation or logging in the inner loop | move to the edges |
| A new Python process per check | one process, many checks; importing pandas alone costs a noticeable fraction of a second |

## Which tool

- **Each step independent of the last:** numpy on whole arrays, or on a 2-D array holding many parameter sets.
- **Each step depends on the last** (positions, stops, cash): do not force it into array form. Vectorise the inputs,
  and keep a small loop for the state. If that loop still dominates, compile it with numba `@njit`.
- **Large tables, joins, group-bys:** polars or DuckDB, which are already multi-threaded. Give them the cores with
  `--threads` and use fewer workers.

## Numerical traps

- A cumulative sum makes rolling sums O(n), but error accumulates over the whole series and one NaN poisons
  everything after it. `sliding_window_view` costs O(n x window) in C and keeps the original arithmetic.
- `np.std` divides by n and pandas `.std()` by n-1.
- pandas aggregations skip NaN; numpy ones propagate it.
- numba `fastmath=True` permits reordering and assumes no NaN. Leave it off for checks.
- `float32` halves memory but changes results; treat it as a different calculation.
- numba compiles on first call. Time the second call, and call it once in `--setup`.
- Ties: if a rewrite shifts a value by 1e-16, `a > b` can flip when they are equal, and one flipped signal
  changes everything after it. If a comparison fails from one bar onwards, look for this or an off-by-one.

## Incremental checks

When data only grows, keep the state at the last bar and process the new ones, provided the state is complete
(position, entry price, cash, indicator memory). Compare against a full run now and then. With tests, use
`pytest --lf` for last failures first and `-x` to stop at the first; run the full suite before reporting.

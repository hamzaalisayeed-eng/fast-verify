# Speeding up backtests without changing them

## Lookahead from vectorising

A bar-by-bar loop cannot see the future by accident. Array code can.

- **Signal and fill on the same bar.** `returns * position` pays you for a bar whose close you used to decide.
  Shift: decided at close t, filled at open t+1 at the earliest.
- **Channels that include the current bar.** `close > high.rolling(20).max()` compares a bar with itself.
- **Centred windows, `shift(-n)`, `bfill`, `interpolate`** all move later data back.
- **Whole-sample statistics**, such as a z-score using the full mean, or a scaler fitted before the split.
- **Resampled bars** labelled by their start time expose the day's close in the morning.
- **Stops and targets in one bar.** OHLC does not say which came first. Keep the original's assumption; the
  pessimistic one is stop first.

Quick test: cut the data at bar T, recompute, and compare signals up to T. Any difference means later bars leaked
in. Repeat for a few T. Unlike comparing with the old version, this also finds leaks the original already had. It
does not find same-bar mistakes (the first two above); for those, check which price each fill uses.

```python
full = signals(prices)
for t in (500, 1500, 4000):
    assert (signals(prices[:t]) == full[:t]).all()  # use equal_nan where NaN is expected
```

## Path dependence

Stops, trailing stops, position limits, compounding and cooldowns depend on earlier trades. Vectorise the
indicators and signals, then loop (or use numba) over bars or, better, only over event bars. Computing
stops as if every signal were taken gives different trades.

## Splitting time into chunks

Splitting one backtest by date and running the pieces in parallel is usually wrong: each piece starts flat, with no
warmup. Split by strategy, symbol or parameter set instead. If time must be split:

- Give each chunk warmup bars before its start and discard that output. A rolling window of n needs at least n - 1.
  Exponential averages never fully forget; take enough bars that the remaining weight is below your tolerance.
- Carry position, entry price, cash and peak equity across the boundary, which forces sequential order, or split only
  where the strategy is known to be flat.
- Walk-forward windows are naturally independent, so they parallelise well.

## Costs and data

- Apply fees per fill, on the traded amount, on both sides, and on reversals twice. Vectorised code often charges
  `position != 0` rather than `position.diff().abs()`.
- If a percentage rate already includes a fixed charge, do not also add the fixed charge.
- Keep slippage in the fast version; "add it later" changes which strategies survive.
- Adjusted prices, delisted symbols, time zones and missing bars must be handled as before. Check bar counts.

## What to compare

Trade list first (time, side, price, size, exit reason) exactly; then the equity curve; then summary metrics. Include
runs with no trades, a stop hit on the entry bar, a gap through the stop, a position open at the end, and NaN bars.

## Large sweeps and selection

Speed makes it easy to try more, and trying more makes the best result less meaningful. For strategies with no edge
at all, the expected best Sharpe ratio over 5 years, assuming independent trials, is about:

| Sets tried | Best annual Sharpe from luck alone |
|---|---|
| 20 | 0.85 |
| 100 | 1.1 |
| 400 | 1.3 |
| 1,000 | 1.5 |
| 10,000 | 1.7 |

(Expected maximum of N standard normals divided by the square root of years. Similar parameter sets are correlated, so
the effective N is smaller, but not 1.)

- Report how many sets were tried, including rejected ones and earlier versions. The runner prints this with `--rank`.
- Keep a final period that neither the sweep nor the screen touches, and use it once.
- A screen on the first two years selects for those years. Do not quote the survivors' full-period result as if
  they were chosen in advance; judge them on data the screen did not see.
- A screen that is a real precondition (enough bars, minimum trade count, valid parameters) does not add this
  bias. One based on profit does.
- Prefer a broad region of good parameters to a single peak.
- For a formal correction look up the deflated Sharpe ratio, White's reality check or probability of backtest
  overfitting.

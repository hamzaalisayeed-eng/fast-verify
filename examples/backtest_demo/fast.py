"""Same check, restructured: load once, vectorise the windows, loop only over the trade state."""
import os

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as windows

HERE = os.path.dirname(os.path.abspath(__file__))
FEE = 0.0005


def load():
    """Runs once per worker. mmap lets every worker share one copy of the prices."""
    return np.load(os.path.join(HERE, "prices.npy"), mmap_mode="r")


def signals(prices, p, lag=1):
    """Signal per bar: 1, 0, or -1 for 'keep'. Entry t uses bars up to t only."""
    _, high, low, close = (np.asarray(x) for x in prices)
    kind, n, m, size = p["strategy"], p["n"], p["m"], len(close)
    out = np.full(size, -1)
    if kind == "ma":
        a, b = np.full(size, np.nan), np.full(size, np.nan)
        a[n - 1:] = windows(close, n).mean(axis=1)
        b[m - 1:] = windows(close, m).mean(axis=1)
        return (a > b).astype(int)
    if kind == "breakout":
        top, bottom = np.full(size, np.inf), np.full(size, -np.inf)
        top[m - 1 + lag:] = windows(high, m).max(axis=1)[:size - m + 1 - lag]  # shifted: excludes bar t
        bottom[n - 1 + lag:] = windows(low, n).min(axis=1)[:size - n + 1 - lag]
        out[close < bottom] = 0
        out[close > top] = 1
        return out
    change = np.diff(close)
    gain = windows(np.maximum(change, 0.0), n).sum(axis=1)
    loss = windows(np.maximum(-change, 0.0), n).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        rsi = np.where(loss == 0, 100.0, 100.0 - 100.0 / (1.0 + gain / loss))
    out[n:][rsi > 100 - m] = 0
    out[n:][rsi < m] = 1
    return out


def simulate(prices, sig, p):
    warm = max(p["n"], p["m"]) + 1
    open_, _, low, close = (np.asarray(x).tolist() for x in prices)  # list access beats array access
    sig, keep_low, equity, peak, drawdown = sig.tolist(), 1 - p["stop"], 1.0, 1.0, 0.0
    entry, position, want, trades, returns = 0.0, 0, 0, 0, []
    for t in range(warm, len(close)):
        start, previous = equity, close[t - 1]
        if want != position:
            equity *= (1 + position * (open_[t] / previous - 1)) * (1 - FEE)
            position, trades, entry, previous = want, trades + 1, open_[t], open_[t]
        if position:
            stop = entry * keep_low
            if low[t] <= stop:
                equity *= (min(stop, open_[t]) / previous) * (1 - FEE)
                position, want, trades = 0, 0, trades + 1
            else:
                equity *= 1 + (close[t] / previous - 1)
        if sig[t] >= 0:
            want = sig[t]
        returns.append(equity / start - 1)
        if equity > peak:
            peak = equity
        elif 1 - equity / peak > drawdown:
            drawdown = 1 - equity / peak
    r = np.array(returns)
    sharpe = float(np.mean(r) / np.std(r) * np.sqrt(252)) if np.std(r) > 0 else 0.0
    return {"final": equity, "sharpe": sharpe, "max_drawdown": drawdown, "trades": trades}


def evaluate(p, prices):
    return simulate(prices, signals(prices, p), p)


def evaluate_standalone(p):
    return evaluate(p, load())


def evaluate_lookahead(p):
    """The classic vectorising bug, kept to show the comparison catches it: the channel includes bar t."""
    prices = load()
    return simulate(prices, signals(prices, p, lag=0), p)

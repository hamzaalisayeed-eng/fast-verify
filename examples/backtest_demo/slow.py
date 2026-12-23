"""A typical first-draft strategy check: correct, but it reloads data and rebuilds windows per bar."""
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FEE = 0.0005  # per side, as a fraction of price


def signal(close, high, low, t, p):
    """Desired position (0 or 1) using bars up to and including t; None = keep the current one."""
    kind, n, m = p["strategy"], p["n"], p["m"]
    if kind == "ma":
        return int(np.mean(close[t - n + 1:t + 1]) > np.mean(close[t - m + 1:t + 1]))
    if kind == "breakout":  # yesterday's channel, so today's bar is not compared with itself
        if close[t] > np.max(high[t - m:t]):
            return 1
        return 0 if close[t] < np.min(low[t - n:t]) else None
    change = np.diff(close[t - n:t + 1])  # rsi
    gain, loss = np.sum(np.maximum(change, 0.0)), np.sum(np.maximum(-change, 0.0))
    rsi = 100.0 if loss == 0 else 100.0 - 100.0 / (1.0 + gain / loss)
    return 1 if rsi < m else (0 if rsi > 100 - m else None)


def evaluate(p):
    prices = np.load(os.path.join(HERE, "prices.npy"))
    open_, high, low, close = prices
    warm = max(p["n"], p["m"]) + 1
    equity, peak, drawdown, entry = 1.0, 1.0, 0.0, 0.0
    position, want, trades, returns = 0, 0, 0, []
    for t in range(warm, len(close)):
        start = equity
        previous = close[t - 1]
        if want != position:  # decided at the last close, filled at this open
            equity *= (1 + position * (open_[t] / previous - 1)) * (1 - FEE)
            position, trades, entry, previous = want, trades + 1, open_[t], open_[t]
        stop = entry * (1 - p["stop"])
        if position and low[t] <= stop:  # path dependent: needs the actual entry price
            equity *= (min(stop, open_[t]) / previous) * (1 - FEE)
            position, want, trades = 0, 0, trades + 1
        else:
            equity *= 1 + position * (close[t] / previous - 1)
        s = signal(close, high, low, t, p)
        if s is not None:
            want = s
        returns.append(equity / start - 1)
        peak = max(peak, equity)
        drawdown = max(drawdown, 1 - equity / peak)
    r = np.array(returns)
    sharpe = float(np.mean(r) / np.std(r) * np.sqrt(252)) if np.std(r) > 0 else 0.0
    return {"final": float(equity), "sharpe": sharpe, "max_drawdown": float(drawdown), "trades": trades}

"""Synthetic prices and the parameter grid."""
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def grid():
    out = []
    for stop in (0.03, 0.08):
        out += [{"strategy": "ma", "n": n, "m": m, "stop": stop} for n in (5, 10, 20) for m in (50, 100, 150, 200)]
        out += [{"strategy": "breakout", "n": n, "m": m, "stop": stop} for n in (10, 20, 30) for m in (20, 40, 60, 80)]
        out += [{"strategy": "rsi", "n": n, "m": m, "stop": stop} for n in (7, 14, 21) for m in (20, 25, 30, 35)]
    return out


def make_prices(bars=80000, seed=7):
    import numpy as np
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0002, 0.01, bars)))
    open_ = np.concatenate([[100.0], close[:-1]]) * np.exp(rng.normal(0, 0.002, bars))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.004, bars)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.004, bars)))
    np.save(os.path.join(HERE, "prices.npy"), np.stack([open_, high, low, close]))

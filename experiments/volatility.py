"""Causal volatility measures and regime labels. Every value at t uses data up to and including t."""
import numpy as np


def log_returns(close):
    c = np.asarray(close, float)
    return np.concatenate([[np.nan], np.log(c[1:] / c[:-1])])


def rolling_std(x, window):
    """Trailing sample standard deviation (ddof=1); NaN until `window` valid values exist."""
    x = np.asarray(x, float)
    out = np.full(len(x), np.nan)
    for t in range(window - 1, len(x)):
        w = x[t - window + 1:t + 1]
        if not np.isnan(w).any():
            out[t] = w.std(ddof=1)
    return out


def true_range(high, low, close):
    h, l, c = (np.asarray(v, float) for v in (high, low, close))
    prev = np.concatenate([[np.nan], c[:-1]])
    tr = np.maximum(h - l, np.maximum(abs(h - prev), abs(l - prev)))
    tr[0] = np.nan  # the previous close is unknown on the first day
    return tr


def atr(high, low, close, window=14, method="wilder"):
    """`wilder`: mean of the first `window` true ranges, then recursive smoothing. `sma`: trailing mean."""
    tr = true_range(high, low, close)
    out = np.full(len(tr), np.nan)
    if len(tr) <= window:
        return out
    if method == "sma":
        for t in range(window, len(tr)):
            out[t] = tr[t - window + 1:t + 1].mean()
    elif method == "wilder":
        out[window] = tr[1:window + 1].mean()
        for t in range(window + 1, len(tr)):
            out[t] = (out[t - 1] * (window - 1) + tr[t]) / window
    else:
        raise ValueError(f"unknown ATR method: {method}")
    return out


def natr(high, low, close, window=14, method="wilder"):
    return 100 * atr(high, low, close, window, method) / np.asarray(close, float)


def regimes(vol, start, history_start=0, expanding=True, q=(0.25, 0.75)):
    """Label vol[start:] 0/1/2 (low/moderate/high). Thresholds never use vol[t] or anything later.

    expanding=True recalibrates daily on vol[history_start:t]; False freezes vol[history_start:start].
    """
    vol = np.asarray(vol, float)
    out = np.full(len(vol), -1)
    fixed = np.nanquantile(vol[history_start:start], q)
    for t in range(start, len(vol)):
        lo, hi = np.nanquantile(vol[history_start:t], q) if expanding else fixed
        out[t] = 0 if vol[t] <= lo else 1 if vol[t] <= hi else 2
    return out


def episodes(mask):
    """Number of maximal consecutive runs of True."""
    m = np.asarray(mask, bool)
    return int(m[0]) + int((m[1:] & ~m[:-1]).sum()) if len(m) else 0

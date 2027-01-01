"""Statistics fixed in the protocol: HAC regression, Holm correction, moving-block bootstrap."""
import math

import numpy as np


def hac(y, x=None, lag=None):
    """OLS of y on a constant (and x) with Newey-West errors. Returns estimate, standard error, t and two-sided normal p of the last coefficient."""
    y = np.asarray(y, float)
    n = len(y)
    X = np.ones((n, 1)) if x is None else np.column_stack([np.ones(n), x])
    lag = math.floor(4 * (n / 100) ** (2 / 9)) if lag is None else lag
    inv = np.linalg.inv(X.T @ X)
    beta = inv @ X.T @ y
    g = X * (y - X @ beta)[:, None]
    S = g.T @ g
    for k in range(1, lag + 1):
        c = g[k:].T @ g[:-k]
        S += (1 - k / (lag + 1)) * (c + c.T)
    se = math.sqrt((inv @ S @ inv)[-1, -1])
    t = beta[-1] / se
    return float(beta[-1]), se, float(t), math.erfc(abs(t) / math.sqrt(2))


def holm(p):
    """Holm-adjusted p values in the original order."""
    p, out, top = np.asarray(p, float), np.empty(len(p)), 0.0
    for k, i in enumerate(np.argsort(p, kind="stable")):
        top = out[i] = max(top, min(1.0, (len(p) - k) * p[i]))
    return out


def block_interval(stat, n, block=20, reps=5000, seed=42, level=.95):
    """Percentile interval of stat(index) over moving blocks drawn from the full calendar series."""
    r = np.random.default_rng(seed)
    v = [stat((r.integers(0, n - block + 1, math.ceil(n / block))[:, None] + np.arange(block)).ravel()[:n]) for _ in range(reps)]
    return [float(q) for q in np.quantile(v, [(1 - level) / 2, (1 + level) / 2])]

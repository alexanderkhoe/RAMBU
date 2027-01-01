"""RAMBU, second version: five checks of each covariate, then the model. Plan: 05_methodology/rambu_covariate_plan.md, section 8."""
import itertools

import numpy as np

import engine as E
from spectral_pilot import CHANNELS, L, channels, p_up, power, rank

VAL, GAP = 184, 60


def unit(X):
    X = X - X.mean(-1, keepdims=True)
    return X / np.maximum(np.sqrt((X ** 2).sum(-1, keepdims=True)), 1e-12)


def shifted(C, t):
    """Power at lags 1..L of every row of C with target t (first L values void): column 0 true, the others with C shifted by GAP..n-GAP days."""
    n = len(t)
    R = np.fft.irfft(np.conj(np.fft.rfft(unit(C))) * np.fft.rfft(unit(t)), n)  # R[q] = sum_s C[s] t[s + q]
    Q = np.r_[0, np.arange(GAP, n - GAP)]
    return sum(R[:, (k + Q) % n] ** 2 for k in range(1, L + 1))


def void(t):
    t = np.array(t, float)
    t[L:] -= t[L:].mean()
    t[:L] = 0
    return t


def residual(t, X):
    n = len(t)
    Z = np.column_stack([np.ones(n - L)] + [c[L - k:n - k] for c in X for k in range(1, L + 1)])
    return np.r_[np.zeros(L), t[L:] - Z @ np.linalg.lstsq(Z, t[L:], rcond=None)[0]]


def max_p(V):
    """p corrected for the rows of V by the largest standardised statistic under each shift."""
    z = (V - V[:, 1:].mean(1, keepdims=True)) / V[:, 1:].std(1, keepdims=True)
    top = z[:, 1:].max(0)
    return [p_up(v, top) for v in z[:, 0]]


def judge(ret, cov, r, B=999):
    """Checks 1, 2 and 5 on training days. Returns corrected p per channel, and beside them the links with the size and the same day."""
    y, own, names = np.sign(ret), channels(ret), list(cov)
    S = abs(ret) * r.choice([-1., 1.], (B, len(ret)))
    V, o = np.array([np.r_[power(own[c], y[None])[0], power(q, np.sign(S))] for c, q in channels(S).items()]), [own[c][0] for c in CHANNELS]
    C = rank(np.stack([cov[k] for k in names]))
    pairs = list(itertools.combinations(range(len(names)), 2))
    out = {"own": min(max_p(V)), "single": dict(zip(names, max_p(shifted(C, residual(y, o)))))}
    q = max_p(shifted(np.stack([C[i] * C[j] for i, j in pairs]), residual(y, o + list(C))))
    out["pairs"] = {f"{names[i]}*{names[j]}": p for (i, j), p in zip(pairs, q)}
    out["size"] = dict(zip(names, max_p(shifted(C, void(rank(abs(ret))[0])))))
    out["same_day"] = {k: float(np.corrcoef(c, y)[0, 1]) for k, c in zip(names, C)}
    return out


def select(j, alpha=.05):
    """(pattern or None, covariates kept)."""
    a = alpha / 3
    single, pairs = [k for k, p in j["single"].items() if p < a], [k for k, p in j["pairs"].items() if p < a]
    keep = [k for k in j["single"] if k in single or any(k in q.split("*") for q in pairs)]
    return "pairs" if pairs else "single" if single else "own" if j["own"] < a else None, keep


def forecast(d, model, keep, S, seed, a, b, e):
    """Train on a..b-1, forecast b..e-1. `linear`: absolute loss with a small penalty; `xgb`: as in the main study."""
    feat = "+".join(keep)
    E.FEATURES.setdefault(feat, tuple(keep))
    if model == "xgb":
        return E.forecast(d, "xgb", S["xgb"], feat, seed, a, b, e)
    from sklearn.linear_model import QuantileRegressor
    w, (y, x, m, s) = S["linear"]["window"], E.design(d, feat, a, b)
    X, Z = E.lag_table(y, x, w, range(a + w, b)), E.lag_table(y, x, w, range(b, e))
    return QuantileRegressor(quantile=.5, alpha=S["linear"]["penalty"], solver="highs").fit(X, y[a + w:b]).predict(Z) * s + m


def gain(y, p):
    return float(100 * (1 - abs(y - p).mean() / abs(y).mean()))

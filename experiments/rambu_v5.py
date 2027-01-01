"""RAMBU v5 (used since D-045; plan sections 35 to 37): the simple version. Five questions, one test for change, one level. Training days only.
Questions: does the value of yesterday of a covariate, or those of the days before, tell the direction (two per covariate); do both covariates of yesterday together?
Settings: ALPHA (level), K (number of shapes), L (past days). rambu_v5_first.py keeps the first draft, which saw yesterday only."""
import numpy as np
from scipy.stats import chi2, norm

from rambu3 import L, lags
from spectral_pilot import CHANNELS, channels, rank

ALPHA, K = .05, 4
YESTERDAY, BEFORE, BOTH = "yesterday", "days before", "both"


def shapes(c, d):
    """Value of d days before as K cosines of its rank: level, distance from the middle, and two finer waves."""
    u = rank(c[None])[0][L - d:len(c) - d] + .5
    return np.cos(np.pi * np.outer(u, np.arange(1, K + 1)))


def clean(X, Q):
    """Orthonormal columns of X after taking Q out."""
    U, s, _ = np.linalg.svd(X - Q @ (Q.T @ X), full_matrices=False)
    return U[:, s > 1e-8 * s[0]]


def gone(e, g):
    """Day after which the link g is gone, or None: largest drop of its running sum beyond the Kolmogorov limit, and nothing clear afterwards."""
    x, n = g * e, len(e)
    b = np.cumsum(x - x.mean()) / (x.std() * n ** .5)
    t = int(np.argmax(b)) + 1
    if t >= n or np.exp(-2 * b[t - 1] ** 2) >= ALPHA:
        return None
    return None if g[t:] @ e[t:] / np.linalg.norm(g[t:]) >= norm.isf(ALPHA) else t


def assess(ret, cov):
    """Advised covariates, total strength (squared correlation beyond chance of what is advised) and one entry per question."""
    y, O = np.sign(ret), channels(ret)
    Q = np.linalg.qr(np.column_stack([np.ones(len(y) - L), lags(np.stack([O[c][0] for c in CHANNELS] + [y]))]))[0]
    e = y[L:] - Q @ (Q.T @ y[L:])
    X = {(k, YESTERDAY): shapes(c, 1) for k, c in cov.items()} | {(k, BEFORE): np.column_stack([shapes(c, d) for d in range(2, L + 1)]) for k, c in cov.items()}
    a, b = (X[k, YESTERDAY] for k in cov)
    last = {(BOTH, YESTERDAY): np.column_stack([a[:, i] * b[:, j] for i in range(K) for j in range(K) if (i + 1) * (j + 1) <= K])}
    limit, use, strength, report = ALPHA / (len(X) + 1), set(), 0., {}
    while X or last:
        T = {}
        for q, F in (X or last).items():
            U = clean(F, Q)
            s = U.T @ e
            r2 = float(s @ s / (e @ e))
            T[q] = float(chi2.sf((len(e) - Q.shape[1]) * r2, U.shape[1])), max(0., r2 - U.shape[1] / len(e)), U @ s
        q = min(T, key=lambda k: T[k][0])
        p, power, g = T[q]
        if p >= limit:
            report |= {k: {"p": t[0], "strength": t[1], "why": "no hint"} for k, t in T.items()}
            last = last if X else {}
            X = {}
            continue
        t = gone(e, g)
        report[q] = {"p": p, "strength": power, "why": "holds" if t is None else "gone", "since": t}
        if t is None:
            use, strength = use | (set(cov) if q[0] == BOTH else {q[0]}), strength + power
        if not X:
            break
        U = clean(X[q] if t is None else np.column_stack([X[q], X[q] * (np.arange(len(e)) >= t)[:, None]]), Q)
        Q, e = np.column_stack([Q, U]), e - U @ (U.T @ e)
        X = {k: F for k, F in X.items() if k[0] != q[0]}  # a covariate is settled once
    return {"advised": sorted(use), "strength": strength, "report": report}

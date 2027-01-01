"""The formulas of 05_methodology/RAMBU_v5_penjelasan.docx, written again from the text with plain regressions, must give the answers of rambu_v5.py (SYNTHETIC series)."""
import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import chi2, norm, rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import rambu_v5 as R  # noqa: E402
import v5_weak as H  # noqa: E402


def formulas(r, cov, K=4, L=5, alpha=.05):
    T, y = len(r), np.sign(r)
    u = {a: (rankdata(x, "ordinal") - .5) / T for a, x in cov.items()}
    phi = lambda a, j, d: np.array([math.cos(math.pi * j * u[a][t - d]) for t in range(L, T)])
    own, big = (rankdata(r, "ordinal") - .5) / T - .5, (rankdata(abs(r), "ordinal") - .5) / T - .5
    two = np.array([big[t] * big[t - 1] if t else 0. for t in range(T)])
    W = np.column_stack([np.ones(T - L)] + [np.array([z[t - d] for t in range(L, T)]) for z in (y, own, big, two) for d in range(1, L + 1)])
    rest = lambda M, v: v - M @ np.linalg.lstsq(M, v, rcond=None)[0]
    e, n = rest(W, y[L:]), T - L
    B = {(a, i): np.column_stack([phi(a, j, d) for d in days for j in range(1, K + 1)]) for i, days in (("yesterday", [1]), ("days before", range(2, L + 1))) for a in cov}
    s, v = cov
    pair = np.column_stack([phi(s, i, 1) * phi(v, j, 1) for i in range(1, K + 1) for j in range(1, K + 1) if i * j <= K])
    level, out, S = alpha / 5, set(), 0.

    def ask(F):
        g = e - rest(np.column_stack([W, F]), e)
        R2, m = g @ g / (e @ e), np.linalg.matrix_rank(np.column_stack([W, F])) - np.linalg.matrix_rank(W)
        return chi2.sf((n - np.linalg.matrix_rank(W)) * R2, m), max(0, R2 - m / n), g

    def gone(g):
        x = g * e
        b = np.cumsum(x - x.mean()) / (x.std() * n ** .5)
        t = int(b.argmax())
        return t + 1 if t + 1 < n and math.exp(-2 * b[t] ** 2) < alpha and sum(x[t + 1:]) / sum(g[t + 1:] ** 2) ** .5 < norm.isf(alpha) else None
    while B:
        A = {k: ask(F) for k, F in B.items()}
        k = min(A, key=lambda q: A[q][0])
        p, kappa, g = A[k]
        if p >= level:
            break
        t = gone(g)
        if t is None:
            out, S = out | {k[0]}, S + kappa
        W = np.column_stack([W, B[k]] + ([] if t is None else [B[k] * (np.arange(n) >= t)[:, None]]))
        e = rest(W, e)
        B = {q: F for q, F in B.items() if q[0] != k[0]}
    p, kappa, g = ask(pair)
    if p < level and gone(g) is None:
        out, S = set(cov), S + kappa
    return sorted(out), S


def test_formulas_equal_code():
    seen = set()
    for f in (H.nothing, H.hint, H.delay1, H.volholds, H.q50, H.new, H.h60):
        for k in range(8):
            r, c = f(np.random.default_rng([5400, k]), 731)
            a, S = formulas(r, c)
            b = R.assess(r, c)
            assert a == b["advised"] and abs(S - b["strength"]) < 1e-8, (f.__name__, k, a, S, b)
            seen.add(tuple(a))
    assert len(seen) >= 3


if __name__ == "__main__":
    test_formulas_equal_code()
    print("formulas equal code")
    for f in (H.hint, H.q50):
        for k in range(3):
            r, c = f(np.random.default_rng([5400, k]), 731)
            print(f.__name__, k, R.assess(r, c))

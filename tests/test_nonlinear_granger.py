"""Checks of the published nonlinear Granger test (EXP-054) on development draws and made-up series only (SYNTHETIC)."""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import nonlinear_granger as N  # noqa: E402
import v5_weak as H  # noqa: E402
from scipy.stats import f as fisher  # noqa: E402


def test_terms_and_f_by_hand():
    r = np.random.default_rng(1)
    ret, cov = r.normal(size=300), {"sent": r.normal(size=300), "lvol": np.cumsum(r.normal(size=300))}
    z = lambda x: (x - x.mean()) / x.std()
    y, a, b = np.sign(ret), *(z(N.rank(cov[k][None])[0]) for k in ("sent", "lvol"))
    w = z(y)
    def rss(cols):
        X = np.column_stack(cols)
        q, _, rank_, _ = np.linalg.lstsq(X, y[3:], rcond=1e-10)
        return ((y[3:] - X @ q) ** 2).sum(), rank_
    lag = lambda x, d: x[3 - d:-d]
    sq = lambda x, v: [lag(x, i) * lag(v, j) for i in (1, 2, 3) for j in (1, 2, 3)]
    base = [np.ones(297)] + [lag(w, d) for d in (1, 2, 3)] + sq(w, w)
    def p(extra):
        (s0, k0), (s1, k1) = rss(base), rss(base + extra)
        return fisher.sf((s0 - s1) / (k1 - k0) / (s1 / (297 - k1)), k1 - k0, 297 - k1)
    both = p(sq(a, b))
    got = N.assess(ret, cov, **N.VERSIONS["P4"])
    assert np.isclose(got["sent"], min(both, p([lag(a, d) for d in (1, 2, 3)] + sq(a, a))), rtol=1e-6)
    assert np.isclose(got["lvol"], min(both, p([lag(b, d) for d in (1, 2, 3)] + sq(b, b))), rtol=1e-6)


def test_components():
    M = np.random.default_rng(2).normal(size=(400, 6)) @ np.random.default_rng(3).normal(size=(6, 18))
    U, Z = N.components(M), (M - M.mean(0)) / M.std(0)
    held = lambda V: ((V.T @ Z) ** 2).sum() / (Z ** 2).sum()
    assert held(U) >= .9 > held(U[:, :-1])


def false(w, made, n=300):
    o = N.VERSIONS[w]
    return float(np.mean([min(N.assess(*made(np.random.default_rng([5900, k])), **o).values()) < .05 / (3 if o["pair"] else 2) for k in range(n)]))


def plain(r):
    return r.normal(size=731), {"sent": r.normal(size=731), "lvol": np.convolve(r.normal(size=760), np.ones(30) / 30, "valid")[:731]}


def same_days(r):
    """As on Bitcoin, but the sizes of the returns in random order: no quiet and wild periods."""
    ret, cov = H.nothing(r, 731)
    return r.permutation(ret), cov


def test_size_and_power():
    """Exact size on normal independent series. On Bitcoin-like returns the published F test need not keep its size (it assumes equal variance); that is shown, not asserted."""
    for w, o in N.VERSIONS.items():
        size, yes = false(w, plain), np.mean([N.assess(*H.hint(np.random.default_rng([5901, k]), 731), **o)["sent"] < .05 / 3 for k in range(60)])
        print(w, "false, normal", round(size, 3), "| Bitcoin-like", round(false(w, lambda r: H.nothing(r, 731)), 3), "| returns in random order", round(false(w, same_days), 3), "| found", round(float(yes), 3), flush=True)
        assert size < .08 and yes > .5, (w, size, yes)


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)

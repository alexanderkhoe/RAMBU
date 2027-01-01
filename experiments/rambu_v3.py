"""RAMBU v3: v2, then an entropy check of any shape on the covariates v2 does not advise (a link that has vanished is left alone). Plan: 05_methodology/rambu_covariate_plan.md, section 29. Training days only.
Entropy reduction: drop in mean log loss of a logistic model of the direction when groups of yesterday's covariate are added to the past of the price and the hints already found."""
import numpy as np
from scipy.stats import chi2

import rambu3
import rambu_v2 as V
from rambu3 import L, lags
from spectral_pilot import CHANNELS, channels, rank

GROUPS, SIDE = 8, 4
VARIANTS = {"v3": {}, "no Granger": {"granger": False}, "6 groups": {"K": 6}, "12 groups": {"K": 12}, "no own past": {"own": False}, "no check over time": {"valid": False}, "no pair groups": {"pair": False}}


def loss(X, t, w):
    """Smallest mean log loss in nats (a trace of ridge against empty groups) and its weights; Newton steps."""
    for _ in range(12):
        p = 1 / (1 + np.exp(-(X @ w)))
        step = np.linalg.solve(X.T @ (X * (p * (1 - p))[:, None]) + 1e-6 * np.eye(len(w)), X.T @ (t - p) - 1e-6 * w)
        w = w + step
        if abs(step).max() < 1e-6:
            break
    m = X @ w
    return float((np.logaddexp(0, m) - t * m).mean()), w


def groups(u, K):
    return np.floor((u + .5) * K).astype(int).clip(0, K - 1)


def dummies(g, K):
    return (g[:, None] == np.arange(1, K)).astype(float)


def still(g, K, y):
    """The check over time of v1, with the usual direction per group in place of a line."""
    keep = rambu3.hits

    def hits(c, y, learn, use):
        z, h = y[L:], c[L - 1:-1].astype(int)
        m = np.array([z[learn][h[learn] == q].mean() if (h[learn] == q).any() else 0. for q in range(K)])
        return np.sign(m[h[use]] - z[learn].mean()) == z[use]
    try:
        rambu3.hits = hits
        return rambu3.lasting(g.astype(float), y)
    finally:
        rambu3.hits = keep


class Rambu:
    """Advice for several limits on the same data; what was computed once is kept."""

    def __init__(self, ret, cov, granger=True, K=GROUPS, own=True, valid=True, pair=True):
        self.y, self.names, self.valid, self.pair, self.K = np.sign(ret), list(cov), valid, pair, K
        self.t = (self.y[L:] > 0).astype(float)
        self.U = rank(np.stack([cov[k] for k in self.names]))
        O = channels(ret)
        self.X = np.column_stack([np.ones(len(self.t))] + ([lags(np.stack([O[c][0] for c in CHANNELS] + [self.y]))] if own else []))
        self.C = V.forms(self.names, self.U)
        self.found = V.search(ret, cov, 1.01, own=own, valid=valid)[0] if granger else []
        self.base, self.seen = {}, {}

    def fit(self, X, w=None):
        return loss(X, self.t, np.zeros(X.shape[1]) if w is None else np.r_[w, np.zeros(X.shape[1] - len(w))])

    def test(self, kept, shapes, what):
        """p, bits, degrees of freedom and check over time of `what` (a covariate or "pair"), given the features `kept` and the groups `shapes`."""
        key = (kept, shapes, what)
        if key not in self.seen:
            G = lambda k, K: groups(self.U[self.names.index(k)], K)
            X = np.column_stack([self.X] + [lags(self.C[k][None]) for k in kept] + [dummies(G(k, self.K)[L - 1:-1], self.K) for k in shapes])
            if what == "pair":  # beyond the groups of each: only what the two tell together
                a, b = (dummies(G(k, SIDE)[L - 1:-1], SIDE) for k in self.names)
                X = np.column_stack([X, a, b])
                Z, g, K = (a[:, :, None] * b[:, None]).reshape(len(a), -1), G(self.names[0], SIDE) * SIDE + G(self.names[1], SIDE), SIDE ** 2
            else:
                g, K = G(what, self.K), self.K
                Z = dummies(g[L - 1:-1], K)
            small = self.fit(X)
            d = max(small[0] - self.fit(np.column_stack([X, Z]), small[1])[0], 0.)
            p = float(chi2.sf(2 * len(self.t) * d, Z.shape[1]))
            self.seen[key] = {"p": p, "bits": d / np.log(2), "df": Z.shape[1], "g": g, "K": K}
        return self.seen[key]

    def holds(self, q):
        if "ok" not in q:
            q["status"] = still(q["g"], q["K"], self.y)["status"] if self.valid else "not checked"
            q["ok"] = bool(V.ok(still(q["g"], q["K"], self.y))) if self.valid else True
        return q["ok"]

    def advise(self, factor=1.):
        """Advised covariates, and what the entropy check found: limits .01 per feature and .01/3 per candidate, both times `factor`."""
        hints = []
        for f in self.found:
            if f["p"] >= V.LIMIT * factor:
                break
            hints.append(f)
        advised = set(V.choose(hints, 2.)[0])
        gone = [f["key"] for f in hints if f["status"] in ("vanished", "reversed")]
        kept, left = tuple(f["key"] for f in hints if f["ok"]), [k for k in self.names if k not in advised and not any(k in q and "x" not in q for q in gone)]  # an unsure hint may be part of another shape
        limit, shapes, extra = V.LIMIT / 3 * factor, (), []
        while left:
            k = min(left, key=lambda k: self.test(kept, shapes, k)["p"])
            q = self.test(kept, shapes, k)
            if q["p"] >= limit:
                break
            extra.append((k, q))
            advised |= {k} if self.holds(q) else set()
            shapes, left = (*shapes, k), [n for n in left if n != k]
        if self.pair and not any("x" in q for q in (*kept, *gone)):
            q = self.test(kept, shapes, "pair")
            if q["p"] < limit:
                extra.append(("pair", q))
                advised |= set(self.names) if self.holds(q) else set()
        return sorted(advised), [{"what": k, "p": q["p"], "bits": q["bits"], "ok": q["ok"], "status": q["status"], "up": [round(float(v), 3) for v in self.shares(q)]} for k, q in extra]

    def shares(self, q):
        """Share of rising days after each group."""
        h = q["g"][L - 1:-1]
        return [self.t[h == j].mean() if (h == j).any() else np.nan for j in range(q["K"])]

    def bits(self):
        """Largest entropy reduction given the own past, less what chance alone gives on average."""
        tests = [self.test((), (), k) for k in (*self.names, "pair")]
        return max(q["bits"] - q["df"] / (2 * len(self.t) * np.log(2)) for q in tests)


def assess(ret, cov, factor=1.):
    """v2's report plus the entropy check."""
    out, r = V.assess(ret, cov, V.LIMIT * factor), Rambu(ret, cov)
    advised, extra = r.advise(factor)
    for q in extra:
        for k in (cov if q["what"] == "pair" else [q["what"]]):
            if k not in out["advised"]:
                out["reasons"][k] = "use, other shape" if q["ok"] else q["status"] if q["status"] in ("vanished", "reversed") else "too weak"
    return out | {"advised": advised, "other shapes": extra, "entropy reduction (bits)": r.bits()}

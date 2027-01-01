"""RAMBU v2 and its ablations A1 to A7: the Granger test decides, the cross-spectrum measures the strength. Plan: 05_methodology/rambu_covariate_plan.md, sections 26 to 26d. Training days only."""
import numpy as np
from scipy.stats import chi2

import rambu3
from rambu3 import GAP, L, lags, lasting, unit
from spectral_pilot import CHANNELS, channels, rank

LIMIT, STEPS = .05 / 5, 5
VARIANTS = {"v2": {}, "A1": {"product": False}, "A2": {"curved": False}, "A3": {"own": False}, "A4": {"valid": False}, "A5": {"days": 1}, "A6": {"rule": "spectral"}, "A7": {"rule": "both"}}
ok = lambda s: s["status"] == "emerging" or (s["status"] not in ("vanished", "reversed") and s["low"] > .5)


def forms(names, U, curved=True, product=True):
    """Features of two covariates: level, distance from the middle, product."""
    C = {(k,): u for k, u in zip(names, U)}
    if curved:
        C |= {(k, "curved"): abs(u) - abs(u).mean() for k, u in zip(names, U)}
    return C | ({(names[0], "x", names[1]): U[0] * U[1]} if product else {})


def basis(X):
    return np.linalg.qr(X)[0]


def granger(Q, e, c, days=L):
    """p, Wald statistic per degree of freedom and past days (BIC) of candidate c; Q: orthonormal basis of the smaller model, e: its residuals. HC0."""
    Z = lags(c[None])[:, :days]
    Z = Z - Q @ (Q.T @ Z)
    n, best = len(e), None
    for p in range(1, days + 1):
        w = np.linalg.solve(Z[:, :p].T @ Z[:, :p], Z[:, :p].T @ e)
        r = e - Z[:, :p] @ w
        bic = n * np.log(r @ r / n) + p * np.log(n)
        if best is None or bic < best[0]:
            best = (bic, p, w, r)
    _, p, w, r = best
    M = Z[:, :p].T @ Z[:, :p]
    g = Z[:, :p] * r[:, None]
    v = M @ w
    W = float(v @ np.linalg.solve(g.T @ g, v))
    return float(chi2.sf(W, p)), W / p, p


def strength(C, e):
    """Sum of squared correlations with 1..L days before, by the cross-spectrum (Parseval)."""
    t = np.r_[np.zeros(L), e]
    R = np.fft.irfft(np.conj(np.fft.rfft(unit(C))) * np.fft.rfft(unit(t)), len(t))
    return (R[:, 1:L + 1] ** 2).sum(1)


def spectral(C, e):
    """p per candidate against shifted copies, corrected by the largest candidate under each shift."""
    t = np.r_[np.zeros(L), e]
    n = len(t)
    R, Q = np.fft.irfft(np.conj(np.fft.rfft(unit(C))) * np.fft.rfft(t), n), np.r_[0, np.arange(GAP, n - GAP)]
    V = sum(R[:, (k + Q) % n] ** 2 for k in range(1, L + 1))
    Z = (V - V[:, 1:].mean(1, keepdims=True)) / V[:, 1:].std(1, keepdims=True)
    top = Z[:, 1:].max(0)
    return np.array([(1 + (top >= z).sum()) / (len(top) + 1) for z in Z[:, 0]]), Z[:, 0]


def search(ret, cov, limit=LIMIT, rule="granger", own=True, valid=True, curved=True, product=True, days=L):
    """Hints in the order found, while p is below the limit; and what the first step saw."""
    y, names = np.sign(ret), list(cov)
    C = forms(names, rank(np.stack([cov[k] for k in names])), curved, product)
    O, t = channels(ret), y[L:]
    X = np.column_stack([np.ones(len(t))] + ([lags(np.stack([O[c][0] for c in CHANNELS] + [y]))] if own else []))  # y: without the directions themselves, a covariate that repeats them looks useful
    found, first = [], None
    while True:
        Q = basis(X)
        e = t - Q @ (Q.T @ t)
        left = [k for k in C if k not in [f["key"] for f in found]]
        if not left:
            break
        g = {k: granger(Q, e, C[k], days) for k in left}
        score = {k: (g[k][0], -g[k][1]) for k in left}
        if rule != "granger":
            p, z = spectral(np.stack([C[k] for k in left]), e)
            score = {k: (p[i], -z[i]) if rule == "spectral" else (max(p[i], min(1., 5 * g[k][0])), -z[i]) for i, k in enumerate(left)}
        if first is None:
            s = strength(np.stack([C[k] for k in left]), e)
            first = {"p": {k: score[k][0] for k in left}, "strength": dict(zip(left, map(float, s))), "wald": {k: g[k][1] for k in left}}
        k = min(left, key=score.get)
        if score[k][0] >= limit or len(found) == STEPS:
            break
        check = lasting(C[k], y) if valid else None
        found.append({"key": k, "p": float(score[k][0]), "ok": bool(ok(check)) if valid else True, "status": check["status"] if valid else "not checked"})
        X = np.column_stack([X, lags(C[k][None])[:, :g[k][2]]])
    return found, first


def choose(found, limit):
    """Advised covariates and features when the search stops at this limit."""
    kept = []
    for f in found:
        if f["p"] >= limit:
            break
        kept += [f["key"]] if f["ok"] else []
    return sorted({k for q in kept for k in q if k not in ("x", "curved")}), kept


def facts(ret, cov):
    """What the reasons need: link without the own past, link with the size of the move, same-day correlation."""
    y, names = np.sign(ret), list(cov)
    U = rank(np.stack([cov[k] for k in names]))
    C, one = forms(names, U), basis(np.ones((len(y) - L, 1)))
    p = lambda t, keys: {k: granger(one, t[L:] - t[L:].mean(), C[k])[0] for k in keys}
    return {"raw": p(y, C), "size": p(rank(abs(ret))[0], [k for k in C if "x" not in k]), "same": {k: float(np.corrcoef(u, y)[0, 1]) for k, u in zip(names, U)}, "days": len(y)}


def reasons(names, found, first, f, limit=LIMIT):
    advised, out = choose(found, limit)[0], {}
    seen = [q for i, q in enumerate(found) if all(r["p"] < limit for r in found[:i + 1])]
    for k in names:
        mine = [q for q in seen if k in q["key"]]
        low = lambda t: min([p for q, p in t.items() if k in q], default=1.) < limit
        out[k] = "use" if k in advised else (mine[0]["status"] if mine[0]["status"] in ("vanished", "reversed") else "too weak") if mine else "covered by another" if low(first["p"]) else "already in the price" if low(f["raw"]) else \
            "size, not direction" if low(f["size"]) else "follows the price" if abs(f["same"][k]) > 1.96 / f["days"] ** .5 else "no hint"
    return out


def assess(ret, cov, limit=LIMIT):
    found, first = search(ret, cov, limit)
    advised, kept = choose(found, limit)
    return {"advised": advised, "features": [list(k) for k in kept], "reasons": reasons(list(cov), found, first, facts(ret, cov), limit), "strength": {" ".join(k): v for k, v in first["strength"].items()}}


def v1(ret, cov):
    """RAMBU v1 as it is, and its order of hints without a limit."""
    usual, keep = rambu3.assess(ret, cov), rambu3.LIMIT
    try:
        rambu3.LIMIT = 1.01
        free = rambu3.assess(ret, cov)["chosen"]
    finally:
        rambu3.LIMIT = keep
    return usual, [{"key": tuple(k), "p": p, "ok": bool(ok(s)), "status": s["status"]} for k, p, s in free]

"""RAMBU v4 (D-040, plan section 30): one table of squared correlations gives decision, strength and entropy. Training days only.
Shapes of a covariate: cosines of its rank; order 1 is the level, order 2 the distance from the middle, higher orders any other shape. Direction is +1 or -1, so its variance is constant and a plain score test is enough."""
import numpy as np
from scipy.stats import chi2, norm

from rambu3 import L, lags
from spectral_pilot import CHANNELS, channels, rank

ORDERS, LIMIT, PERIODS, SIMPLE_FIRST = 8, .05 / 3, 4, True
WHOLE, CHANGED = True, True  # what is taken out once a covariate is settled: all its shapes; a link that is gone, period by period


def cosines(u, K):
    return 2 ** .5 * np.cos(np.pi * np.outer(u + .5, np.arange(1, K + 1)))


def start(ret, cov):
    """What of the direction the past of the price leaves (length 1 per day on average), and the blocks of shapes per candidate."""
    y, O, names = np.sign(ret), channels(ret), list(cov)
    Q = np.linalg.qr(np.column_stack([np.ones(len(y) - L), lags(np.stack([O[c][0] for c in CHANNELS] + [y]))]))[0]
    A, B = (cosines(u, ORDERS) for u in rank(np.stack([cov[k] for k in names])))
    past = lambda F, d: F[L - d:len(F) - d]
    B_ = {k: {"level": past(F[:, :1], 1), "distance from the middle": past(F[:, 1:2], 1), "other shape": past(F[:, 2:], 1), "older days": np.column_stack([past(F[:, :2], d) for d in range(2, L + 1)])} for k, F in zip(names, (A, B))}
    P = (A[:, :3, None] * B[:, None, :3]).reshape(len(A), 9)
    B_["both"] = {"product": past(P[:, :1], 1), "other shape": past(P[:, 1:], 1)}
    return Q, y[L:], B_


def test(e, F, Q):
    """p and squared correlation of a block with the rest of the direction, and the block cleaned of what is known."""
    F = np.linalg.qr(F - Q @ (Q.T @ F))[0]
    s = F.T @ e
    r2 = float(s @ s / (e @ e))
    return float(chi2.sf((len(e) - Q.shape[1]) * r2, F.shape[1])), r2, F


def combine(p):
    """One p for the blocks of a candidate (Cauchy combination); with SIMPLE_FIRST the weights fall as 1, 1/2, 1/3, 1/4."""
    w = 1 / np.arange(1, len(p) + 1) if SIMPLE_FIRST else np.ones(len(p))
    return float(.5 - np.arctan(w / w.sum() @ np.tan((.5 - np.clip(p, 1e-15, 1 - 1e-6)) * np.pi)) / np.pi)


def holds(e, F):
    """Is the link gone in the most recent one, two or three quarters? Along the direction found on all days, the earlier quarters are compared with the later ones; the later ones must also fail to follow what the earlier ones taught."""
    part = np.minimum(np.arange(len(e)) * PERIODS // len(e), PERIODS - 1)
    S = np.stack([F[part == j].T @ e[part == j] for j in range(PERIODS)])
    g = F @ S.sum(0)
    n, m = np.bincount(part), np.array([g[part == j] @ e[part == j] for j in range(PERIODS)]) / (g @ g / len(e)) ** .5
    gone = []
    for j in range(1, PERIODS):
        early, late = m[:j].sum() / n[:j].sum(), m[j:].sum() / n[j:].sum()
        drop = (early - late) / (1 / n[:j].sum() + 1 / n[j:].sum()) ** .5
        w, r = F[part >= j] @ S[:j].sum(0), e[part >= j]
        follows = float(w @ r / max((w @ w) ** .5, 1e-12))
        if drop > norm.isf(.05 / (PERIODS - 1)) and follows < norm.isf(.05):
            gone.append((drop, follows))
    if not gone:
        return "holds"
    return "reversed" if max(gone)[1] < -norm.isf(.025) else "vanished"  # judged where the drop is largest


def settle(Q, e, blocks, F, state):
    """Take a settled covariate out of the direction, so that a related covariate or the pair cannot repeat what it told."""
    X = [*blocks.values()] if WHOLE else [F]
    if CHANGED and state != "holds":
        part = np.minimum(np.arange(len(e)) * PERIODS // len(e), PERIODS - 1)
        X += [F * (part == j)[:, None] for j in range(1, PERIODS)]
    X = np.column_stack(X)
    X = X - Q @ (Q.T @ X)
    U, s, _ = np.linalg.svd(X, full_matrices=False)
    U = U[:, s > 1e-8 * s[0]]
    return np.column_stack([Q, U]), e - U @ (U.T @ e)


def table(todo, C, e, Q):
    """All blocks of the candidates: p, squared correlation and cleaned block, and one p per candidate."""
    T = {k: {b: test(e, F, Q) for b, F in C[k].items()} for k in todo}
    return T, {k: combine([t[0] for t in T[k].values()]) for k in todo}


WAY = {"level": ("high: down", "high: up"), "distance from the middle": ("extreme: down", "extreme: up"), "product": ("same side: down", "same side: up")}


def profile(T, C, e, limit):
    """The answer for one candidate as a vector, one entry per shape: strength beyond chance, p, way (only for shapes of one column) and, for a clear shape, whether it still holds. It explains; the advice uses the one p and the clearest shape."""
    out = {}
    for b, (p, r2, F) in T.items():
        x = {"strength": max(0., r2 - F.shape[1] / len(e)), "p": p, "holds": holds(e, F) if p < limit else None}
        if b in WAY:
            up = float(C[b][:, 0] @ e) * (-1 if b == "level" else 1) > 0  # order 1 falls as the covariate rises
            x["way"] = WAY[b][up]
        out[b] = x
    return out


def assess(ret, cov, limit=LIMIT):
    Q, y, C = start(ret, cov)
    left, out, e = list(cov), {}, y - Q @ (Q.T @ y)
    raw = table(left, C, y - y.mean(), Q[:, :1])[1]  # the past of the price left in: only for the reason
    while "both" not in out:
        todo = left or ["both"]
        T, p = table(todo, C, e, Q)
        k = min(todo, key=p.get)
        if p[k] >= limit:
            out |= {q: {"p": p[q], "use": False, "why": "already in the price" if raw.get(q, 1) < limit else "no hint", "profile": profile(T[q], C[q], e, limit)} for q in todo}
            left = []
            continue
        b = min(T[k], key=lambda b: T[k][b][0])
        _, r2, F = T[k][b]
        state = holds(e, F)
        out[k] = {"p": p[k], "use": state == "holds", "why": b if state == "holds" else state, "strength": r2, "profile": profile(T[k], C[k], e, limit)}
        if k == "both":
            break
        Q, e = settle(Q, e, C[k], F, state)
        left = [q for q in left if q != k]
    use = {k for k in cov if out[k]["use"]} | (set(cov) if out["both"]["use"] else set())
    return {"advised": sorted(use), "detail": out}

"""RAMBU, third version: a check of its own for each of five properties, and a reason for every covariate. Plan: 05_methodology/rambu_covariate_plan.md, sections 9 and 10. Training days only."""
import itertools

import numpy as np

from spectral_pilot import CHANNELS, L, channels, rank
from rambu2 import GAP, unit

PERIODS, LIMIT = 4, .05 / 3


def cuts(n):
    return [slice(*q) for q in itertools.pairwise(np.linspace(L, n, PERIODS + 1).astype(int))]


def strengths(C, t):
    """Two statistics per row of C (all days; summed over periods), column 0 true, the others with C shifted by GAP..n-GAP days."""
    n = len(t)
    Q, F = np.r_[0, np.arange(GAP, n - GAP)], np.conj(np.fft.rfft(unit(C)))

    def part(s):
        y = np.zeros(n)
        y[s] = t[s] - t[s].mean()
        R = np.fft.irfft(F * np.fft.rfft(y), n)
        return sum(R[:, (k + Q) % n] ** 2 for k in range(1, L + 1))
    return part(slice(L, n)), sum(part(s) for s in cuts(n))


def test(C, t):
    """p per row, corrected by the largest row under each shift, and the standardised statistic."""
    Z = np.maximum(*((V - V[:, 1:].mean(1, keepdims=True)) / V[:, 1:].std(1, keepdims=True) for V in strengths(C, t)))
    top = Z[:, 1:].max(0)
    return np.array([(1 + (top >= z).sum()) / (len(top) + 1) for z in Z[:, 0]]), Z[:, 0]


def lags(X):
    """Values 1..L days before, for days L..n-1."""
    n = X.shape[1]
    return np.column_stack([c[L - k:n - k] for c in X for k in range(1, L + 1)])


def remove(t, X):
    Z = np.column_stack([np.ones(len(t) - L), lags(X)])
    return np.r_[np.zeros(L), t[L:] - Z @ np.linalg.lstsq(Z, t[L:], rcond=None)[0]]


def hits(c, y, learn, use):
    """Right or wrong on the days `use` of the direction told by the last L values, weights learned on `learn`."""
    Z = lags(c[None])
    w = np.linalg.lstsq(Z[learn], y[L:][learn] - y[L:][learn].mean(), rcond=None)[0]
    return np.sign(Z[use] @ w) == y[L:][use]


def lasting(c, y):
    """Share of right directions (old, new, all) and status. Clear: the 95% interval leaves out 50%."""
    n = len(y) - L
    p = np.concatenate([np.full(s.stop - s.start, i) for i, s in enumerate(cuts(len(y)))])
    assert len(p) == n
    old = np.concatenate([hits(c, y, (p != i) & (p < 3), p == i) for i in range(3)])
    new = hits(c, y, p < 3, p == 3)
    late = np.flatnonzero(p == 3)
    halves = np.array_split(late, 2)
    own = np.concatenate([hits(c, y, halves[1], halves[0]), hits(c, y, halves[0], halves[1])])
    half = lambda v: .98 / len(v) ** .5
    a, b, s = old.mean(), new.mean(), own.mean()
    clear_old, clear_new = a - half(old) > .5, b - half(new) > .5
    drop = a - b > 1.96 * (.25 / len(old) + .25 / len(new)) ** .5
    status = "reversed" if b + half(new) < .5 else "emerging" if not clear_old and s - half(own) > .5 else ("weakened" if clear_new else "vanished") if clear_old and drop else "lasting" if clear_new else "not sure"
    every = np.r_[old, new]
    return {"right": float(every.mean()), "low": float(every.mean() - half(every)), "old": float(a), "new": float(b), "new_by_itself": float(s), "status": status}


def assess(ret, cov):
    """Chosen channels, status, and the report per covariate."""
    y, own = np.sign(ret), channels(ret)
    names, O = list(cov), np.stack([own[c][0] for c in CHANNELS])
    U = rank(np.stack([cov[k] for k in names]))
    D = abs(U) - abs(U).mean(1, keepdims=True)
    pairs = list(itertools.combinations(range(len(names)), 2))
    fam = {"single": ([(k,) for k in names] + [(k, "curved") for k in names], np.concatenate([U, D])), "pair": ([(names[i], "x", names[j]) for i, j in pairs], np.stack([U[i] * U[j] for i, j in pairs]))}
    void = lambda t: np.r_[np.zeros(L), t[L:]]
    p_own, z_own = test(O, void(y))
    first, raw, chosen, t = {}, {f: dict(zip(q[0], test(q[1], void(y))[0])) for f, q in fam.items()}, [], remove(y, O)
    size = dict(zip(fam["single"][0], test(fam["single"][1], void(rank(abs(ret))[0]))[0]))
    lost = {}
    while True:
        best, now = None, {}
        for f, (keys, C) in fam.items():
            p, z = test(C, t)
            for i, k in enumerate(keys):
                now[k] = p[i]
                if p[i] < LIMIT and k not in [c[0] for c in chosen] and (best is None or (p[i], -z[i]) < best[:2]):
                    best = (p[i], -z[i], k, C[i])
        if not first:
            first = now
        elif chosen:
            lost |= {k: chosen[-1][0] for k in now if first[k] < LIMIT and now[k] >= LIMIT and k not in lost and k not in [c[0] for c in chosen]}
        if best is None or len(chosen) == 5:
            break
        chosen.append((best[2], float(best[0]), lasting(best[3], y)))
        t = remove(t, best[3][None])
    ok = lambda s: s["status"] == "emerging" or (s["status"] not in ("vanished", "reversed") and s["low"] > .5)
    keep = [c for c in chosen if ok(c[2])]
    advised = {k for c in keep for k in c[0] if k in names}
    report = {}
    for i, k in enumerate(names):
        mine = [q for q in first if k in q]
        used = [c for c in chosen if k in c[0]]
        same = float(np.corrcoef(U[i], y)[0, 1])
        report[k] = {"reason": "use" if k in advised else ("too weak" if used[0][2]["status"] not in ("vanished", "reversed") else used[0][2]["status"]) if used else
                     f"covered by {' '.join(lost[next(q for q in mine if q in lost)])}" if any(q in lost for q in mine) else "already in the price" if any(raw["pair" if "x" in q else "single"][q] < LIMIT for q in mine) else
                     "size, not direction" if min(size[(k,)], size[(k, "curved")]) < LIMIT else "follows the price" if abs(same) > 1.96 / len(y) ** .5 else "no hint",
                     "p_level": float(first[(k,)]), "p_curved": float(first[(k, "curved")]), "p_best_pair": float(min(first[q] for q in mine if "x" in q)), "p_size": float(min(size[(k,)], size[(k, "curved")])),
                     "same_day": same, "alone": lasting(U[i], y)}
    # two levels: is the covariate useful, and through which features
    levels = {k: {"useful": k in advised, "features": ["product with " + (c[0][2] if c[0][0] == k else c[0][0]) if "x" in c[0] else "distance from the middle" if "curved" in c[0] else "level" for c in keep if k in c[0]]} for k in names}
    return {"levels": levels, "own_p": dict(zip(CHANNELS, map(float, p_own))), "own": bool(min(p_own) < LIMIT), "own_right": {c: lasting(O[i], y) for i, c in enumerate(CHANNELS)}, "chosen": [[list(c[0]), c[1], c[2]] for c in chosen], "kept": [list(c[0]) for c in keep], "advised": sorted(advised), "report": report}

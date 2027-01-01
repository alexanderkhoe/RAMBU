"""Weak points of RAMBU v4 on made-up series and development draws only (nothing from the draws of EXP-044). Parts: alarms, errors, linked, length, gone."""
import sys
from collections import Counter

import numpy as np

import engine as E
import rambu_v3 as W
import rambu_v4 as Z
from rambu_v3_test import ALL, answer
from rambu_v4_test import VARIANTS, advice, path
from two_covariates import make

MAIN = ("sent", "lvol")


def slow(r, n, a=.98):
    x, e = np.zeros(n), r.normal(size=n)
    for i in range(1, n):
        x[i] = a * x[i - 1] + e[i]
    return x


def size(r, n):
    return np.exp(np.cumsum(r.normal(0, .1, n)) * .3) * abs(r.standard_t(4, n))


def told(r, want, right, late=None, cut=1.):
    """Directions that follow yesterday's 'want' on a share of the days; after 'cut' with share 'late'."""
    n = len(want)
    share = np.where(np.arange(n) < cut * n, right, right if late is None else late)
    s = r.choice([-1., 1.], n)
    s[1:] = np.where(r.random(n - 1) < share[1:], want[:-1], -want[:-1])
    return s


def alarms(reps=1500):
    P, C = {}, []
    for k in range(reps):
        r = np.random.default_rng([4200, k])
        n = 731
        ret, cov = r.choice([-1., 1.], n) * size(r, n), {"sent": r.normal(size=n), "lvol": slow(r, n)}
        Q, y, B = Z.start(ret, cov)
        T, p = Z.table([*cov, "both"], B, y - Q @ (Q.T @ y), Q)
        for c in T:
            for b, t in T[c].items():
                P.setdefault((c, b), []).append(t[0])
            P.setdefault((c, "one p"), []).append(p[c])
        C.append(bool(Z.assess(ret, cov)["advised"]))
    for k, v in P.items():
        print("alarms", k, "p<.05:", round(100 * np.mean(np.array(v) < .05), 1), "p<.0167:", round(100 * np.mean(np.array(v) < Z.LIMIT), 1))
    print("alarms, something advised", 100 * np.mean(C))


def errors(cases):
    for c in cases:
        n, why, use, var = Counter(), Counter(), Counter(), Counter()
        for k in range(90, 100):
            d = make(c, k)
            for h, (a, b, _) in enumerate(E.refits(d["days"])):
                ret, cov, want = d["ret"][a:b], {q: d[q][a:b] for q in MAIN}, set(answer(c, h))
                A = Z.assess(ret, cov)
                got = set(A["advised"])
                n["right" if got == want else "extra" if got > want else "missed" if got < want else "other"] += 1
                for q, x in A["detail"].items():
                    if x["use"]:
                        use[q + ": " + x["why"]] += 1
                    elif x["why"] in ("vanished", "reversed") and (q in want or q == "both" and want):
                        why["valid hint judged gone"] += 1
                for v, o in VARIANTS.items():
                    var[v] += set(advice(*path(ret, cov, **o), Z.LIMIT)) == want
        print(f"errors {c:26s}", {q: round(v / .6) for q, v in n.items()}, dict(why), "| decided by", dict(use), "|", {v: round(q / .6) for v, q in var.items()}, flush=True)


def linked(reps=150):
    """Only sentiment tells; the second covariate goes along with it. Then: sentiment tells by level and by shape at once."""
    for rho in (0, .5, .8, .95):
        c = {"v3": Counter(), "v4": Counter()}
        for k in range(reps):
            r = np.random.default_rng([4300, k])
            a = r.normal(size=731)
            b = rho * a + (1 - rho ** 2) ** .5 * r.normal(size=731)
            cov = {"sent": a, "lvol": b}
            ret = told(r, np.where(a > .4, 1., -1.), .68) * size(r, 731)
            c["v3"]["+".join(W.Rambu(ret, cov).advise()[0])] += 1
            c["v4"]["+".join(Z.assess(ret, cov)["advised"])] += 1
        print("linked, correlation", rho, {w: {q or "none": round(100 * v / reps) for q, v in x.items()} for w, x in c.items()}, flush=True)
    best, total, true = [], [], []
    for k in range(reps):
        r = np.random.default_rng([4400, k])
        a, b = r.normal(size=731), r.normal(size=731)
        want = np.where((a > .8) | ((a > -.6) & (a < 0)), 1., -1.)
        ret, cov = told(r, want, .75) * size(r, 731), {"sent": a, "lvol": b}
        Q, y, B = Z.start(ret, cov)
        T, _ = Z.table(["sent"], B, y - Q @ (Q.T @ y), Q)
        v = [t[1] for t in T["sent"].values()]
        best.append(max(v)), total.append(sum(v)), true.append(.25)
    print("strength, two shapes at once: best block", round(np.mean(best), 3), "sum of blocks", round(np.mean(total), 3), "true", .25)


def length(reps=150):
    for n in (180, 365, 731, 1462, 2924):
        o = {}
        for name, right in (("none", .5), ("level 60", .6), ("level 55", .55)):
            x = []
            for k in range(reps):
                r = np.random.default_rng([4500, n, k])
                a, b = r.normal(size=n), slow(r, n)
                ret = told(r, np.sign(a), right) * size(r, n)
                x.append(Z.assess(ret, {"sent": a, "lvol": b})["advised"])
            o[name] = {"something": round(100 * np.mean([bool(q) for q in x])), "right": round(100 * np.mean([q == ([] if name == "none" else ["sent"]) for q in x]))}
        print("length", n, o, flush=True)


def gone(reps=150):
    for name, late, cut in (("holds", .65, 1.), ("weaker in last quarter (.65 to .57)", .57, .75), ("gone since half", .5, .5), ("gone in last quarter", .5, .75), ("gone in last eighth", .5, .875), ("reversed in last quarter", .35, .75), ("reversed in last eighth", .35, .875)):
        c = {"v3": 0, "v4": 0}
        for k in range(reps):
            r = np.random.default_rng([4600, k])
            a, b = r.normal(size=731), slow(r, 731)
            ret, cov = told(r, np.sign(a), .65, late, cut) * size(r, 731), {"sent": a, "lvol": b}
            c["v3"] += bool(W.Rambu(ret, cov).advise()[0])
            c["v4"] += bool(Z.assess(ret, cov)["advised"])
        print("gone,", name, "advised %:", {w: round(100 * v / reps) for w, v in c.items()}, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "errors":
        errors(ALL[int(sys.argv[2])::int(sys.argv[3])])
    else:
        globals()[sys.argv[1]]()

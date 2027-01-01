"""PILOT (SYNTHETIC development draws and made-up series): where and why RAMBU v5 (candidate) errs, beside v4, with options for each part. Parts: keep <file> (store the windows of draws 90 to 109), why <file>, hard."""
import pickle
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.stats import norm

import engine as E
import rambu_v4 as Z
import rambu_v5 as R
from rambu_v3_test import ALL, KNOWN, MAIN
from rambu_v4_test import answer
from two_covariates import LINKED, SHAPES, make
from v4_weak import size, slow, told

KOLMOGOROV = R.gone


def andrews(e, g):
    """Largest standardised difference between before and after, 15% of the days left out at both ends; one-sided 5% limit from Andrews (1993), from memory and to be checked."""
    x, n = g * e, len(e)
    w = np.arange(1, n) / n
    z = np.cumsum(x - x.mean())[:-1] / (x.std() * n ** .5) / (w * (1 - w)) ** .5
    z[(w < .15) | (w > .85)] = -9
    t = int(np.argmax(z)) + 1
    return t if z[t - 1] > 7.17 ** .5 and g[t:] @ e[t:] / np.linalg.norm(g[t:]) < norm.isf(R.ALPHA) else None


def periods(e, g):
    """The check of v4 on the same direction g."""
    return None if Z.holds(e, g[:, None] / np.linalg.norm(g)) == "holds" else len(e) // 2


OPTIONS = {"v5": (4, KOLMOGOROV), "K 2": (2, KOLMOGOROV), "K 3": (3, KOLMOGOROV), "K 6": (6, KOLMOGOROV), "no check": (4, lambda e, g: None), "andrews": (4, andrews), "periods of v4": (4, periods)}


def every(ret, cov):
    out = {"v4": (Z.assess(ret, cov)["advised"], None)}
    for w, (R.K, R.gone) in OPTIONS.items():
        x = R.assess(ret, cov)
        out[w] = x["advised"], {k: q["why"] for k, q in x["report"].items()}
    return out


def store(job):
    c, k = job
    d = make(c, k)
    return [(c, k, h, d["ret"][a:b], {q: d[q][a:b] for q in MAIN}) for h, (a, b, _) in enumerate(E.refits(d["days"]))]


def judge(rows):
    out = []
    for c, k, h, ret, cov in rows:
        want, x = answer(c, h), every(ret, cov)
        r = {w: g == want for w, (g, _) in x.items()}
        g, why = x["v5"]
        miss, extra = set(want) - set(g), set(g) - set(want)
        r["error"] = "" if g == want else "judged gone, wrongly" if miss and any(why.get(q) == "gone" for q in [*miss, "both"]) else "missed" if miss and not extra else "still believed" if extra and c == "vanished" else "wrong or extra covariate" if extra else "other"
        out.append((c, k, r))
    return out


def reps(job):
    name, f, want, n = job
    hit = Counter()
    for k in range(400):
        r = np.random.default_rng([5000, n, k])
        ret, cov = f(r, n)
        for w, (g, _) in every(ret, cov).items():
            hit[w] += g == want
    return name, n, {w: round(hit[w] / 4, 1) for w in ("v4", *OPTIONS)}


def iid(r, n): return {"sent": r.normal(size=n), "lvol": slow(r, n)}
def nothing(r, n): return r.choice([-1., 1.], n) * size(r, n), iid(r, n)
def trend(r, n):
    c = iid(r, n)
    return np.where(r.random(n) < .55, 1., -1.) * size(r, n), c
def hint(r, n, right=.65, late=None, cut=1., slow_=False, delay=0):
    c = iid(r, n)
    x = c["lvol"] if slow_ else c["sent"]
    return told(r, np.roll(np.sign(x - np.median(x)), delay), right, late, cut) * size(r, n), c
def h60(r, n): return hint(r, n, .60)
def delay1(r, n): return hint(r, n, delay=1)
def slowdelay(r, n): return hint(r, n, slow_=True, delay=1)
def q50(r, n): return hint(r, n, late=.5, cut=.5)
def q75(r, n): return hint(r, n, late=.5, cut=.75)
def q90(r, n): return hint(r, n, late=.5, cut=.9)
def new(r, n):
    c = iid(r, n)
    s = told(r, np.sign(c["sent"]), .7)
    s[:n // 2] = r.choice([-1., 1.], n // 2)
    return s * size(r, n), c
def volholds(r, n): return hint(r, n, slow_=True)
def vol75(r, n): return hint(r, n, late=.5, cut=.75, slow_=True)
def heavy(r, n):
    c = iid(r, n)
    c["sent"] = r.standard_cauchy(n)
    return told(r, np.sign(c["sent"]), .65) * size(r, n), c


HARD = [("no hint", nothing, []), ("no hint, price mostly rises", trend, []), ("hint 60%", h60, ["sent"]), ("hint 65%", hint, ["sent"]), ("hint 65%, volatility", volholds, ["lvol"]), ("hint 65%, extreme values", heavy, ["sent"]), ("one day later, sentiment", delay1, ["sent"]), ("one day later, volatility", slowdelay, ["lvol"]), ("began half-way", new, ["sent"]), ("gone half-way", q50, []), ("gone, last quarter", q75, []), ("gone, last tenth", q90, []), ("volatility gone, last quarter", vol75, [])]

if __name__ == "__main__":
    t0 = time.time()
    with ProcessPoolExecutor(4) as ex:
        if sys.argv[1] == "keep":
            pickle.dump(list(ex.map(store, [(c, k) for c in [*ALL, *LINKED] for k in range(90, 90 + int(sys.argv[3]))])), open(sys.argv[2], "wb"))
        if sys.argv[1] == "why":
            Q = sum(ex.map(judge, pickle.load(open(sys.argv[2], "rb")), chunksize=5), [])
            G = {"all": ALL, "known": KNOWN, "new": list(SHAPES), "linked": list(LINKED), "60%": [c for c in KNOWN if c.endswith(" 60")]} | {c: [c] for c in [*ALL, *LINKED]}
            print(["v4", *OPTIONS], "errors of v5")
            for g, cs in G.items():
                q = [r for c, _, r in Q if c in cs]
                print(f"{g:27s}", [round(100 * float(np.mean([r[w] for r in q])), 1) for w in ("v4", *OPTIONS)], {k: round(100 * v / len(q), 1) for k, v in Counter(r["error"] for r in q).most_common() if k})
        if sys.argv[1] == "hard":
            for name, n, h in ex.map(reps, [(a, f, w, n) for a, f, w in HARD for n in ((365, 731, 1462) if a in ("no hint", "hint 60%") else (731,))]):
                print(f"{name:32s} {n:5d}", h, flush=True)
    print(f"{time.time() - t0:.0f} s")

"""EXP-046 (SYNTHETIC): RAMBU v4 against MAPS, FEDE and known tests on draws 41 to 70. Plan: 05_methodology/rambu_covariate_plan.md, section 33, rules S1 to S3. Parts: v4, tests, time. Outside a run: rambu_sota.py rules
EXP-050: the same for RAMBU v5 (plan section 37; parts v5 and time; the known tests are read from EXP-046). Outside a run: rambu_sota.py rules v5"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import binom

import engine as E
import rambu_ablation as A
import rambu_fede as F
import rambu_rivals as Q
import rambu_v2 as V
import rambu_v3 as W
import rambu_v4 as Z
import rambu_v5 as R5
from rambu_choice import SETTINGS
from rambu_v3_test import FACTORS, MAIN
from rambu_v4_test import advice, limit, path
from rambu_v5_test import USUAL as LIMIT5, path5
from two_covariates import make

GRID = (*FACTORS, 1.)
TESTS = ("granger", "granger_product", "with_without_linear", "with_without_rf", "shuffled_copies")
USUAL = {"granger": .025, "granger_product": .05 / 3, "with_without_linear": .025, "with_without_rf": .025, "shuffled_copies": .025}


def tests(ret, cov, seed, S, only=TESTS):
    """The known tests of rambu_rivals.advise with their p values kept (same steps, same random numbers)."""
    y0, r, out = np.sign(ret), np.random.default_rng([3800, seed]), {}
    y, U = y0[Q.L:], dict(zip(MAIN, V.rank(np.stack([cov[k] for k in MAIN]))))
    own = Q.past(y0, Q.L)
    base = np.column_stack([np.ones(len(y)), own])
    linear, tree = lambda X, t, N: N @ Q.ols(X, t)[0], lambda X, t, N: Q.forest(seed, S).fit(X, t).predict(N)
    single = lambda c: Q.wald(base, Q.past(c, Q.lag_count(base, [c], y)), y)
    if {"granger", "granger_product"} & set(only):
        p = {k: single(U[k]) for k in MAIN}
        out["granger"] = p
        if "granger_product" in only:
            both = single(U[MAIN[0]] * U[MAIN[1]])
            out["granger_product"] = {k: min(p[k], both) for k in MAIN}
    if "with_without_linear" in only:
        low = Q.later(linear, base, y)
        out["with_without_linear"] = {k: Q.clark_west(y[361:], low, Q.later(linear, np.column_stack([base, Q.past(U[k], Q.lag_count(base, [U[k]], y))]), y)) for k in MAIN}
    if "with_without_rf" in only:
        full = Q.later(tree, np.column_stack([own, *(Q.past(U[k], Q.L) for k in MAIN)]), y)
        out["with_without_rf"] = {k: Q.clark_west(y[361:], Q.later(tree, np.column_stack([own, *(Q.past(U[j], Q.L) for j in MAIN if j != k)]), y), full) for k in MAIN}
    if "shuffled_copies" in only:
        wins, n = dict.fromkeys(MAIN, 0), len(ret)
        for i in range(Q.ROUNDS):
            copies = [np.roll(U[k], int(r.integers(Q.GAP, n - Q.GAP))) for k in MAIN]
            g = Q.forest(seed * 1000 + i, S).fit(np.column_stack([own, *(Q.past(c, Q.L) for c in (*U.values(), *copies))]), y).feature_importances_[Q.L:].reshape(4, Q.L).max(1)
            for j, k in enumerate(MAIN):
                wins[k] += g[j] > g[2:].max()
        out["shuffled_copies"] = {k: float(binom.sf(wins[k] - 1, Q.ROUNDS, .5)) for k in MAIN}
    return {k: out[k] for k in only}


def series(case, draw, half):
    d = make(case, draw)
    a, b, _ = E.refits(d["days"])[half]
    return d["ret"][a:b], {k: d[k][a:b] for k in MAIN}


def work(job):
    what, case, draw, half, S = job
    ret, cov = series(case, draw, half)
    row = {"case": case, "draw": draw, "half": half}
    if what == "v4":
        s = path(ret, cov)
        return row | {"advice": {"v4": ["+".join(advice(*s, c * Z.LIMIT)) for c in GRID]}}
    if what == "v5":
        s = path5(ret, cov)
        return row | {"advice": {"v5": ["+".join(advice(*s, c * LIMIT5)) for c in GRID]}}
    return row | {"tests": tests(ret, cov, draw * 10 + half, S)}


def clock(case, draw, i, S):
    """Milliseconds of one answer per method, one process, order turning."""
    ret, cov = series(case, draw, i % 6)
    ways = {"v2": lambda: V.assess(ret, cov), "v3": lambda: W.Rambu(ret, cov).advise(), "v4": lambda: Z.assess(ret, cov), "v5": lambda: R5.assess(ret, cov), "M1 score": lambda: A.maps(ret, cov, i, "M1", 0), "M1 decision": lambda: A.maps(ret, cov, i, "M1"), "M2 decision": lambda: A.maps(ret, cov, i, "M2")} | {w: (lambda w=w: tests(ret, cov, i, S, (w,))) for w in TESTS}
    out, names = {}, list(ways)
    for w in names[i % len(names):] + names[:i % len(names)]:
        t = time.perf_counter()
        ways[w]()
        out[w] = 1000 * (time.perf_counter() - t)
    return out


def level(rows, w):
    """Largest limit on p with something advised in at most 5% of the half-years without a hint (p is discrete for shuffled copies)."""
    m = np.array([min(r["tests"][w].values()) for r in rows])
    good = [x for x in np.unique(m) if (m <= x).mean() <= .05]
    return float(max(good)) if good else 0.


def rules(new="v4"):
    """S1 to S3 for the version named new; the limits of all methods are set on the same half-years without a hint."""
    R = A.read("EXP-046")
    old = {e: A.read(e) for e in ("EXP-039", "EXP-040", "EXP-043")}
    need = {("none", k, h) for k in range(1001, 1201) for h in range(6)}, {(c, k, h) for c in A.SCORED for k in range(41, 71) for h in range(6)}
    cal, ev = R["calibrate"], R["evaluate"]
    assert set(cal) == need[0] and set(ev) == need[1] and all({"advice", "tests"} <= set(r) for r in [*cal.values(), *ev.values()]), (len(cal), len(ev))
    draws, T = range(41, 71), {}
    put = lambda w, say: T.__setitem__(w, {c: np.array([np.mean([say(c, k, h) == A.answer(c, h) for h in range(6)]) for k in draws]) for c in A.SCORED})
    lim = {"v4": limit(list(cal.values()), "v4")}
    put("v4", lambda c, k, h: [q for q in ev[c, k, h]["advice"]["v4"][lim["v4"]].split("+") if q])
    if new == "v5":
        R5_ = A.read("EXP-050")
        assert set(R5_["calibrate"]) == need[0] and set(R5_["evaluate"]) == need[1]
        lim["v5"], R["time"] = limit(list(R5_["calibrate"].values()), "v5"), R5_["time"]
        put("v5", lambda c, k, h: [q for q in R5_["evaluate"][c, k, h]["advice"]["v5"][lim["v5"]].split("+") if q])
    for e, names in (("EXP-039", ("v1", "v2")), ("EXP-040", ("M1", "M2"))):
        for w in names:
            lim[w] = A.calibrated(list(old[e]["calibrate"].values()), w)
            put(w, lambda c, k, h: A.advice(old[e]["evaluate"][c, k, h], w, lim[w]))
    for w in ("F1", "F2", "F3", "F4 return", "F4 direction"):
        x = F.limits(F.values(list(old["EXP-043"]["calibrate"].values()), w))
        put(w, lambda c, k, h: F.advise(F.values([old["EXP-043"]["evaluate"][c, k, h]], w)[0], x))
    for w in TESTS:
        lim[w] = level(list(cal.values()), w)
        put(w, lambda c, k, h: sorted(q for q, p in ev[c, k, h]["tests"][w].items() if p <= lim[w]))
        put(w + ", usual limit", lambda c, k, h: sorted(q for q, p in ev[c, k, h]["tests"][w].items() if p < USUAL[w]))
    P = {"all": A.SCORED, "known shapes": [c for c in A.SCORED if c not in A.GROUPS["unforeseen shape"]], "vanished": ["vanished"], "both": [c for c in A.SCORED if c.startswith("both")]} | A.GROUPS
    show = lambda w, c: (lambda x: [round(float(x.mean()), 1), round(float(x.std(ddof=1)), 1)])(100 * A.over(T, w, c))
    minus = lambda w, tests_, c=A.SCORED: A.gap(A.over(T, new, c), A.over(T, w, c), tests_)
    S = {"S1": {w: minus(w, 4) for w in ("M1", "F1", "F2", "F3")}, "S2": {"M2": minus("M2", 1)}, "S3": {w: minus(w, 5) for w in TESTS}}
    ms = {}
    for r in R["time"].values():
        for w, x in r["ms"].items():
            ms.setdefault(w, []).append(x)
    out = {"label": "SYNTHETIC, exploratory; 30 draws, mean and standard deviation", "rules": {s: q | {"holds": all(v[1] > 0 for v in q.values())} for s, q in S.items()}, "limits": lim, "table": {w: {g: show(w, c) for g, c in P.items()} | {"per case": {c: show(w, [c]) for c in A.SCORED}} for w in T},
           f"{new} minus, 95%": {w: {g: minus(w, 1, c) for g, c in P.items()} for w in T if w != new}, "ms, median and quartiles": {w: np.percentile(x, [50, 25, 75]).round(1).tolist() for w, x in ms.items()}}
    (E.ROOT / "results" / {"v4": "rambu_sota.json", "v5": "rambu_sota_v5.json"}[new]).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out["rules"]))
    for w, q in out["table"].items():
        print(w, {k: v for k, v in q.items() if k != "per case"})
    print(out["ms, median and quartiles"])


if __name__ == "__main__":
    if sys.argv[1:2] == ["rules"]:
        rules(*sys.argv[2:3])
        sys.exit()
    cfg, out, t0, rows = json.loads(Path(os.environ["RW_CONFIG"]).read_text(encoding="utf-8")), Path(os.environ["RW_RUN_DIR"]), time.time(), []
    S = json.loads(SETTINGS.read_text(encoding="utf-8"))["settings"]["rf"]
    for q in cfg["parts"]:
        cases = ["none"] if q["part"] == "calibrate" else A.SCORED
        if q["part"] == "time":
            clock("none", 1, 0, S)  # warm-up, not kept
            rows += [{"part": "time", "case": c, "draw": k, "half": i % 6, "ms": clock(c, k, i, S)} for i, (c, k) in enumerate((c, k) for k in range(*q["draws"]) for c in cases)]
            continue
        jobs, n = [(cfg["what"], c, k, h, S) for k in range(*q["draws"]) for c in cases for h in range(6)], 0
        with ProcessPoolExecutor(cfg["workers"]) as ex:
            for r in ex.map(work, jobs, chunksize=4):
                rows.append({"part": q["part"]} | r)
                n += 1
                if n % 300 == 0:
                    print(q["part"], n, "of", len(jobs), f"{time.time() - t0:.0f} s", flush=True)
    (out / "rows.json").write_text(json.dumps(rows), encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps({"metrics": {"rows": len(rows), "seconds": time.time() - t0}}), encoding="utf-8")

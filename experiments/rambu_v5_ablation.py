"""EXP-052 (SYNTHETIC): ablation of RAMBU v5 by its three inspirations (Granger test, entropy, spectral measure) and the change test. Plan: 05_methodology/rambu_covariate_plan.md, sections 38 and 38b, rules I1 to I4.
Forecasts for I3b are made by strength_test.py (EXP-053). Outside a run: rambu_v5_ablation.py rules"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import chi2

import engine as E
import rambu_ablation as A
import rambu_v5 as R5
from rambu3 import L, lags
from rambu_choice import TRAINED
from rambu_v3_test import ALL, KNOWN, MAIN
from rambu_v4_test import GRID, advice, answer
from rambu_v5_test import FROM, GROUPS, LATE, WEAK
from spectral_pilot import CHANNELS, channels
from strength_test import APART, interval
from two_covariates import CASES, LINKED, SHAPES, make

VERSIONS = {"v5": {}, "without Granger": {"past": False, "take": False}, "without entropy": {"K": 1, "pair": False}, "without delays": {"before": False}, "without change test": {"check": False},
            "Granger only": {"K": 1, "pair": False, "before": False, "check": False}, "plus entropy": {"before": False, "check": False},
            "past of the price stays": {"past": False}, "settled stays": {"take": False}, "level only": {"K": 1}, "no both": {"pair": False}, "K = 2": {"K": 2}, "K = 6": {"K": 6}, "K = 8": {"K": 8}}  # plus delays = without change test
TARGET = {"without Granger": [APART, *LINKED], "without entropy": ["extreme 60", "extreme 70", "unforeseen 70", "unforeseen 80", *SHAPES, "both 60", "both 65", "both 70", "both 80"], "without delays": list(LATE), "without change test": ["vanished"]}


def path(ret, cov, past=True, take=True, K=R5.K, pair=True, before=True, check=True):
    """Everything one version can answer, for any limit: order of the covariates, and the pair after none, one or two of them. With no option this is rambu_v5_test.path5."""
    y, O, keep = np.sign(ret), channels(ret), R5.K
    Q = np.linalg.qr(np.column_stack([np.ones(len(y) - L), *([lags(np.stack([O[c][0] for c in CHANNELS] + [y]))] if past else [])]))[0]
    e = y[L:] - Q @ (Q.T @ y[L:])
    R5.K = K
    X = {(k, 1): R5.shapes(c, 1) for k, c in cov.items()} | ({(k, 2): np.column_stack([R5.shapes(c, d) for d in range(2, L + 1)]) for k, c in cov.items()} if before else {})
    R5.K = keep
    a, b = (X[k, 1] for k in cov)
    both = np.column_stack([a[:, i] * b[:, j] for i in range(K) for j in range(K) if (i + 1) * (j + 1) <= K])
    gone = R5.gone if check else lambda e, g: None

    def ask(F):
        U = R5.clean(F, Q)
        s = U.T @ e
        return float(chi2.sf((len(e) - Q.shape[1]) * float(s @ s / (e @ e)), U.shape[1])), U @ s
    steps, pairs = [], []
    while True:
        if pair:
            p, g = ask(both)
            pairs.append((p, gone(e, g) is None))
        else:
            pairs.append((1., False))
        if not X:
            return steps, pairs
        T = {q: ask(F) for q, F in X.items()}
        q = min(T, key=lambda k: T[k][0])
        t = gone(e, T[q][1])
        steps.append((q[0], T[q][0], t is None))
        if take:
            U = R5.clean(X[q] if t is None else np.column_stack([X[q], X[q] * (np.arange(len(e)) >= t)[:, None]]), Q)
            Q, e = np.column_stack([Q, U]), e - U @ (U.T @ e)
        X = {k: F for k, F in X.items() if k[0] != q[0]}


def usual(o):
    """Usual limit of a version: 5% divided by its number of questions."""
    return R5.ALPHA / (len(MAIN) * (1 + o.get("before", True)) + o.get("pair", True))


def work(job):
    part, case, draw, half = job
    if part == "late":
        ret, cov = LATE[case](np.random.default_rng([5600, draw]), 731)
    else:
        d = make(case, draw)
        a, b, _ = E.refits(d["days"])[half]
        ret, cov = d["ret"][a:b], {k: d[k][a:b] for k in MAIN}
    x = R5.assess(ret, cov)
    P = {w: path(ret, cov, **o) for w, o in VERSIONS.items()}
    assert advice(*P["v5"], usual({})) == x["advised"], job
    return {"part": part, "case": case, "draw": draw, "half": half, "S": x["strength"], "use": bool(x["advised"]), "path": P}


def say(r, w, c):
    return advice(*r["path"][w], GRID[c] * usual(VERSIONS[w]))


def limit(rows, w):
    share = [np.mean([bool(say(r, w, c)) for r in rows]) for c in range(len(GRID) - 1)]
    return int(np.flatnonzero(np.maximum.accumulate(share) <= .05)[-1])


def scores(R, q):
    """Share exactly right per draw (per series for the delayed hints), by version and case."""
    T, draws = {}, sorted({k[1] for k in R["evaluate"]})
    for w, c in q.items():
        T[w] = {x: np.array([np.mean([say(R[p][x, k, h], w, c) == answer(x, h) for h in range(6)]) for k in draws]) for p, cases in (("evaluate", ALL), ("linked", list(LINKED))) for x in cases}
        T[w] |= {x: np.array([say(R["late"][x, k, 0], w, c) == ["sent"] for k in sorted({j[1] for j in R["late"]})], float) for x in LATE}
    return T


def strength(F):
    """Gain over the random walk in %, per draw over all half-years: each model whenever something is advised, and only above the limit of its group."""
    draws = sorted({r["draw"] for r in F})
    gain = lambda m, use: np.array([100 * sum((r["walk"] - r["error"][m]) for r in F if r["draw"] == k and use(r)) / sum(r["walk"] for r in F if r["draw"] == k) for k in draws])
    limit_of = {m: FROM[g] for g, M in GROUPS.items() for m in M}
    with_, without = {m: gain(m, lambda r: r["use"] and r["S"] > limit_of[m]) for m in TRAINED}, {m: gain(m, lambda r: r["use"]) for m in TRAINED}
    over = lambda G, M: np.mean([G[m] for m in M], 0)
    chosen = np.array([100 * sum(r["walk"] - r["error"]["rf" if r["S"] > FROM["trees"] else "linear"] for r in F if r["draw"] == k and r["use"] and r["S"] > FROM["linear"]) / sum(r["walk"] for r in F if r["draw"] == k) for k in draws])
    return {"I3b": interval(over(with_, TRAINED) - over(without, TRAINED), 5), "groups, with minus without": {g: interval(over(with_, M) - over(without, M)) for g, M in GROUPS.items()},
            "groups, with": {g: interval(over(with_, M)) for g, M in GROUPS.items()}, "groups, without": {g: interval(over(without, M)) for g, M in GROUPS.items()},
            "ways to act": {"always random forest": interval(gain("rf", lambda r: True)), "random forest when advised": interval(without["rf"]), "chosen by strength": interval(chosen), "chosen minus random forest when advised": interval(chosen - without["rf"]), "always the random walk": 0}, "half-years": len(F), "advised": sum(r["use"] for r in F)}


def rules():
    R = A.read("EXP-052")
    assert {k: len(v) for k, v in R.items()} == {"calibrate": 1200, "evaluate": 60 * 6 * len(ALL), "linked": 60 * 6 * len(LINKED), "late": 800, "weak": 10 * 6 * len(WEAK)}, {k: len(v) for k, v in R.items()}
    cal = list(R["calibrate"].values())
    q = {w: limit(cal, w) for w in VERSIONS}
    parts = {"all 30": ALL, "known": KNOWN, "new shapes": list(SHAPES), "links of 60%": ["sentiment 60", "volatility 60", "both 60"], "no hint": ["none"]} | {"target of " + w: c for w, c in TARGET.items()} | {"already in the price": [APART], "linked": list(LINKED), "forms": TARGET["without entropy"][:12], "both": TARGET["without entropy"][12:]}
    out = {"label": "SYNTHETIC, exploratory; 60 new draws, 400 new series; mean and standard deviation, differences with 95% intervals", "false advice at the usual level, %": {w: round(100 * float(np.mean([bool(say(r, w, len(GRID) - 1)) for r in cal])), 2) for w in VERSIONS}, "limit, times the usual": {w: round(float(GRID[c]), 3) for w, c in q.items()}}
    T = scores(R, q)
    spread = lambda w, c: (lambda x: [round(float(x.mean()), 1), round(float(x.std(ddof=1)), 1)])(100 * A.over(T, w, c))
    out["table"] = {w: {g: spread(w, c) if c != list(LATE) else [spread(w, c)[0]] for g, c in parts.items()} | {"per case": {c: round(100 * float(T[w][c].mean()), 1) for c in T[w]}} for w in VERSIONS}
    out["v5 minus"] = {w: {g: A.gap(A.over(T, "v5", c), A.over(T, w, c), 1) for g, c in parts.items()} for w in VERSIONS if w != "v5"}
    F = []
    for p in sorted((E.ROOT / "runs").glob("EXP-053-R*/rows.json")):
        F += json.loads(p.read_text(encoding="utf-8")) if "COMPLETED" in (p.parent / "run_metadata.json").read_text(encoding="utf-8") else []
    assert len(F) == 10 * 6 * len(CASES) and all(set(TRAINED) <= set(r["error"]) for r in F), len(F)
    F = [r | {k: R["weak" if r["case"] in WEAK else "evaluate"][r["case"], r["draw"], r["half"]][k] for k in ("S", "use")} for r in F if r["case"] != APART]
    out["strength"] = strength(F)
    J = {i: A.gap(A.over(T, "v5", TARGET[w]), A.over(T, w, TARGET[w]), 5) for i, w in (("I1", "without Granger"), ("I2", "without entropy"), ("I3a", "without delays"), ("I4", "without change test"))} | {"I3b": out["strength"]["I3b"]}
    out["rules"] = {i: {"v5 minus": J[i], "holds": J[i][1] > 0} for i in sorted(J)}
    (E.ROOT / "results/rambu_v5_ablation.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out["rules"]), "\n", json.dumps(out["strength"]))
    for w in VERSIONS:
        print(w, out["limit, times the usual"][w], out["false advice at the usual level, %"][w], {g: v[0] for g, v in out["table"][w].items() if g != "per case"})
    for w, v in out["v5 minus"].items():
        print("v5 minus", w, v)


if __name__ == "__main__":
    if sys.argv[1:2] == ["rules"]:
        rules()
        sys.exit()
    cfg, out, t0 = json.loads(Path(os.environ["RW_CONFIG"]).read_text(encoding="utf-8")), Path(os.environ["RW_RUN_DIR"]), time.time()
    cases = {"calibrate": ["none"], "evaluate": ALL, "linked": list(LINKED), "late": list(LATE), "weak": WEAK}
    jobs = [(p, c, k, h) for p, (a, b) in cfg["draws"].items() for k in range(a, b) for c in cases[p] for h in (range(1) if p == "late" else range(6))]
    rows = []
    with ProcessPoolExecutor(cfg["workers"]) as ex:
        for r in ex.map(work, jobs, chunksize=20):
            rows.append(r)
            if len(rows) % 2000 == 0:
                print(len(rows), "of", len(jobs), f"{time.time() - t0:.0f} s", flush=True)
    (out / "rows.json").write_text(json.dumps(rows), encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps({"metrics": {"rows": len(rows), "seconds": time.time() - t0}}), encoding="utf-8")

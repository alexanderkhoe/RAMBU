"""The nonlinear Granger test of Péguin-Feissolle, Strikholm and Teräsvirta (2013) beside RAMBU v5 (EXP-054). SYNTHETIC. Plan: section 39.
Second-order Taylor terms of three past days, principal components explaining 90%, F test in one equation. Run through launch.py; `rules` judges."""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import f as fisher

import engine as E
import rambu_ablation as A
import rambu_v5 as R5
from rambu_sota import level, series
from rambu_v3_test import ALL, KNOWN, MAIN
from rambu_v4_test import GRID, advice, answer, limit
from rambu_v5_test import USUAL as LIMIT5, path5
from spectral_pilot import rank

DAYS, SHARE = 3, .9
VERSIONS = {"P1": dict(raw=True, cross=True, pc=True, pair=False), "P2": dict(raw=False, cross=True, pc=True, pair=True),
            "P3": dict(raw=False, cross=False, pc=True, pair=True), "P4": dict(raw=False, cross=False, pc=False, pair=True)}


def past(x):
    """Three past days of a series with mean zero and variance one."""
    x = (x - x.mean()) / x.std()
    return np.column_stack([x[DAYS - d:len(x) - d] for d in range(1, DAYS + 1)])


def squares(X):
    return np.column_stack([X[:, i] * X[:, j] for i in range(DAYS) for j in range(i, DAYS)])


def products(X, Z):
    return np.column_stack([X[:, i] * Z[:, j] for i in range(DAYS) for j in range(DAYS)])


def components(M):
    """Largest principal components of the standardised terms that together explain at least 90% of the variation."""
    M = (M - M.mean(0)) / M.std(0)
    U, s, _ = np.linalg.svd(M, full_matrices=False)
    return U[:, :int(np.searchsorted(np.cumsum(s ** 2) / (s ** 2).sum(), SHARE - 1e-12)) + 1]


def span(M):
    U, s, _ = np.linalg.svd(M / np.linalg.norm(M, axis=0).clip(1e-300), full_matrices=False)
    return U[:, s > 1e-8 * s[0]]


def test(y, base, M, pc):
    """p value of the F test that the terms M add nothing to base."""
    Q = span(base)
    e = y - Q @ (Q.T @ y)
    Z = components(M) if pc else M
    U = span(Z - Q @ (Q.T @ Z))
    gain, q = float(((U.T @ e) ** 2).sum()), U.shape[1]
    left = len(y) - Q.shape[1] - q
    return float(fisher.sf(gain / q / ((e @ e - gain) / left), q, left))


def assess(ret, cov, raw, cross, pc, pair):
    """p value per covariate; a covariate also counts when both together tell (pair)."""
    y = ret if raw else np.sign(ret)
    Y, X = past(y), {k: past(cov[k] if raw else rank(cov[k][None])[0]) for k in MAIN}
    base, y = np.column_stack([np.ones(len(Y)), Y, squares(Y)]), y[DAYS:]
    p = {k: test(y, base, np.column_stack([x, squares(x)] + ([products(Y, x)] if cross else [])), pc) for k, x in X.items()}
    if pair:
        both = test(y, base, products(*X.values()), pc)
        p = {k: min(v, both) for k, v in p.items()}
    return p


def work(job):
    case, draw, half = job
    ret, cov = series(case, draw, half)
    s = path5(ret, cov)
    return {"case": case, "draw": draw, "half": half, "advice": {"v5": ["+".join(advice(*s, c * LIMIT5)) for c in GRID]}, "tests": {w: assess(ret, cov, **o) for w, o in VERSIONS.items()}}


def clock(case, draw, i):
    ret, cov = series(case, draw, i % 6)
    ways = {"v5": lambda: R5.assess(ret, cov)} | {w: (lambda o=o: assess(ret, cov, **o)) for w, o in VERSIONS.items()}
    names, out = list(ways), {}
    for w in names[i % 5:] + names[:i % 5]:
        t = time.perf_counter()
        ways[w]()
        out[w] = 1000 * (time.perf_counter() - t)
    return out


def rules():
    R, out = A.read("EXP-054"), {"label": "SYNTHETIC, exploratory"}
    split = lambda s: sorted(q for q in s.split("+") if q)
    for name, cal, ev, draws, cases in (("new draws", "calibrate", "evaluate", range(391, 451), ALL), ("draws of MAPS and FEDE", "calibrate old", "evaluate old", range(41, 71), A.SCORED)):
        c, v = list(R[cal].values()), R[ev]
        assert len(c) == 1200 and len(v) == len(draws) * len(cases) * 6, (len(c), len(v))
        lim = {"v5": limit(c, "v5")} | {w: level(c, w) for w in VERSIONS}
        say = lambda r, w: split(r["advice"]["v5"][lim["v5"]]) if w == "v5" else sorted(k for k, p in r["tests"][w].items() if p <= lim[w])
        T = {w: {q: np.array([np.mean([say(v[q, k, h], w) == sorted(answer(q, h)) for h in range(6)]) for k in draws]) for q in cases} for w in lim}
        G = {"22 cases": A.SCORED} | ({"8 new shapes": [q for q in ALL if q not in A.SCORED]} if cases is ALL else {}) | A.GROUPS | {"vanished": ["vanished"], "already in the price": ["already in the price"]} | {k + f" {h}": [f"{k} {h}"] for k in ("sentiment", "volatility", "both") for h in (60, 65, 70)}
        mean = lambda w, q: [round(100 * float(x), 1) for x in (A.over(T, w, q).mean(), A.over(T, w, q).std(ddof=1))]
        S = {w: A.gap(A.over(T, "v5", A.SCORED), A.over(T, w, A.SCORED), 4) for w in VERSIONS}
        out[name] = {"v5 minus, corrected for 4": S, "v5 better than each": all(x[1] > 0 for x in S.values()), "limits": lim | {"v5": GRID[lim["v5"]] * LIMIT5}, "table": {w: {g: mean(w, q) for g, q in G.items()} for w in T},
                     "v5 minus, 95%": {w: {g: A.gap(A.over(T, "v5", q), A.over(T, w, q), 1) for g, q in G.items()} for w in VERSIONS},
                     "false advice, no hint": {w: round(100 * float(np.mean([bool(say(r, w)) for (q, _, _), r in v.items() if q == "none"])), 1) for w in T},
                     "false advice at 5% by theory": {w: round(100 * float(np.mean([min(r["tests"][w].values()) < .05 / (3 if VERSIONS[w]["pair"] else 2) for r in c])), 1) for w in VERSIONS}}
    ms = {}
    for r in R["time"].values():
        for w, x in r["ms"].items():
            ms.setdefault(w, []).append(x)
    out["ms, median and quartiles"] = {w: np.percentile(x, [50, 25, 75]).round(1).tolist() for w, x in ms.items()}
    out["S4"] = out["new draws"]["v5 better than each"]
    (E.ROOT / "results/nonlinear_granger.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for n in ("new draws", "draws of MAPS and FEDE"):
        o = out[n]
        print(n, o["v5 minus, corrected for 4"], o["v5 better than each"], o["limits"], o["false advice, no hint"], o["false advice at 5% by theory"])
        for w, t in o["table"].items():
            print(" ", w, {g: x[0] for g, x in t.items()}, t["22 cases"])
        for w, t in o["v5 minus, 95%"].items():
            print("  v5 -", w, t)
    print(out["ms, median and quartiles"], "S4", out["S4"])


if __name__ == "__main__":
    if sys.argv[1:] == ["rules"]:
        rules()
        sys.exit()
    cfg, out, t0, rows = json.loads(Path(os.environ["RW_CONFIG"]).read_text(encoding="utf-8")), Path(os.environ["RW_RUN_DIR"]), time.time(), []
    clock("none", 1, 0)  # warm-up, not kept
    rows += [{"part": "time", "case": c, "draw": k, "half": i % 6, "ms": clock(c, k, i)} for i, (c, k) in enumerate((c, k) for k in cfg["time"] for c in KNOWN)]
    with ProcessPoolExecutor(cfg["workers"]) as ex:
        for q in cfg["parts"]:
            cases = {"none": ["none"], "all": ALL, "scored": A.SCORED}[q["cases"]]
            jobs = [(c, k, h) for k in range(*q["draws"]) for c in cases for h in range(6)]
            rows += [{"part": q["part"]} | r for r in ex.map(work, jobs, chunksize=20)]
            print(q["part"], len(jobs), f"{time.time() - t0:.0f} s", flush=True)
    (out / "rows.json").write_text(json.dumps(rows), encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps({"metrics": {"rows": len(rows), "seconds": time.time() - t0}}), encoding="utf-8")

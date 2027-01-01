"""EXP-038 (SYNTHETIC): RAMBU against simpler advisers on one price and two covariates. Plan: 05_methodology/rambu_covariate_plan.md, section 25. Outside a run: rambu_rivals.py rules"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import binom, chi2, norm

import engine as E
from rambu3 import assess
from rambu_choice import SETTINGS
from rambu_two import MAIN, WANT
from spectral_pilot import rank
from two_covariates import CASES, make

L, ALPHA, ROUNDS, SHIFTS, GAP = 5, .05, 20, 99, 30


def past(c, p):
    """Values 1..p days before, for days L..n-1."""
    return np.column_stack([c[L - k:len(c) - k] for k in range(1, p + 1)])


def ols(X, y):
    w = np.linalg.lstsq(X, y, rcond=None)[0]
    return w, y - X @ w


def lag_count(base, cs, y):
    """Number of past days by BIC."""
    n = len(y)
    return min(range(1, L + 1), key=lambda p: n * np.log(np.mean(ols(np.column_stack([base, *(past(c, p) for c in cs)]), y)[1] ** 2)) + p * len(cs) * np.log(n))


def wald(base, C, y):
    """Robust (HC0) p value that all weights of C are zero."""
    X = np.column_stack([base, C])
    w, e = ols(X, y)
    B = np.linalg.inv(X.T @ X)
    V, k = B @ ((X * e[:, None] ** 2).T @ X) @ B, C.shape[1]
    return float(chi2.sf(w[-k:] @ np.linalg.solve(V[-k:, -k:], w[-k:]), k))


def clark_west(y, small, large):
    """One-sided p value that the larger of two nested models forecasts better."""
    f = (y - small) ** 2 - (y - large) ** 2 + (small - large) ** 2
    s = f.std(ddof=1)
    return 1. if s == 0 else float(norm.sf(f.mean() / (s / len(f) ** .5)))


def forest(seed, S):
    from xgboost import XGBRFRegressor
    return XGBRFRegressor(n_estimators=100, max_depth=S["depth"], min_child_weight=S["leaf"], subsample=.632, colsample_bynode=S["share"], random_state=seed, n_jobs=1)


def later(fit, X, y, start=361, step=61):
    """Forecasts of the days from `start` on, refitted every `step` days on all days before."""
    out = np.empty(len(y))
    for a in range(start, len(y), step):
        out[a:a + step] = fit(X[:a], y[:a], X[a:a + step])
    return out[start:]


def advise(ret, cov, seed, S):
    """Set of advised covariates per rival."""
    y0, r = np.sign(ret), np.random.default_rng([3800, seed])
    y, U = y0[L:], dict(zip(MAIN, rank(np.stack([cov[k] for k in MAIN]))))
    base, out = np.column_stack([np.ones(len(y)), past(y0, L)]), {}
    linear = lambda X, t, Z: Z @ ols(X, t)[0]
    cand = {(k,): U[k] for k in MAIN}
    p = {k: wald(base, past(c, lag_count(base, [c], y)), y) for k, c in (cand | {MAIN: U[MAIN[0]] * U[MAIN[1]]}).items()}
    out["granger"] = [k for k in MAIN if p[(k,)] < ALPHA / 2]
    out["granger_product"] = [k for k in MAIN if min(p[(k,)], p[MAIN]) < ALPHA / 3]
    low = later(linear, base, y)
    out["with_without_linear"] = [k for k in MAIN if clark_west(y[361:], low, later(linear, np.column_stack([base, past(U[k], lag_count(base, [U[k]], y))]), y)) < ALPHA / 2]
    tree = lambda X, t, Z: forest(seed, S).fit(X, t).predict(Z)
    own = past(y0, L)
    full = later(tree, np.column_stack([own, *(past(U[k], L) for k in MAIN)]), y)
    out["with_without_rf"] = [k for k in MAIN if clark_west(y[361:], later(tree, np.column_stack([own, *(past(U[j], L) for j in MAIN if j != k)]), y), full) < ALPHA / 2]
    wins, n = dict.fromkeys(MAIN, 0), len(ret)
    for i in range(ROUNDS):
        copies = [np.roll(U[k], int(r.integers(GAP, n - GAP))) for k in MAIN]
        g = forest(seed * 1000 + i, S).fit(np.column_stack([own, *(past(c, L) for c in (*U.values(), *copies))]), y).feature_importances_[L:].reshape(4, L).max(1)
        for j, k in enumerate(MAIN):
            wins[k] += g[j] > g[2:].max()
    out["shuffled_copies"] = [k for k in MAIN if binom.sf(wins[k] - 1, ROUNDS, .5) < ALPHA / 2]
    out["maps"] = maps(ret, U, r)
    return out


def maps_score(D, y, k):
    N = np.argpartition(D, k, axis=1)[:, :k]
    return float(abs((y[:, None] * y[N]).mean(1)).mean())


def maps(ret, U, r):
    """Neighbours by the values of the day before; agreement of directions, against time-shifted copies of one covariate."""
    y, n = np.sign(ret)[1:], len(ret)
    far = lambda c: np.subtract.outer(c[:-1], c[:-1]) ** 2
    z = {k: c / c.std() for k, c in (U | {"ret": rank(ret[None])[0]}).items()}
    D, k = {a: far(c) for a, c in z.items()}, int(np.log2(n - 1))
    whole = sum(D.values()) + np.diag(np.full(n - 1, np.inf))
    true, use = maps_score(whole, y, k), []
    for a in U:
        rest = sum(v for b, v in D.items() if b != a) + np.diag(np.full(n - 1, np.inf))
        null = [maps_score(rest + far(np.roll(z[a], int(s))), y, k) for s in r.integers(GAP, n - GAP, SHIFTS)]
        if (1 + sum(v >= true for v in null)) / (SHIFTS + 1) < ALPHA / 2:
            use.append(a)
    return use


def answer(case, half):
    """Right set, or None where there is no right answer."""
    kind, hit = CASES[case]
    if kind in WANT and hit >= .55:
        return sorted(WANT[kind]) if hit >= .6 else None
    return ["sent"] if kind == "vanished" and half < 2 else []


def work(job):
    case, draw, half, S = job
    d = make(case, draw)
    a, b, _ = E.refits(d["days"])[half]
    cov = {k: d[k][a:b] for k in MAIN}
    out = {"rambu": assess(d["ret"][a:b], cov)["advised"]} | advise(d["ret"][a:b], cov, draw * 10 + half, S)
    return {"case": case, "draw": draw, "half": half, "advised": {k: sorted(v) for k, v in out.items()}}


def rules():
    R = [r for p in sorted((E.ROOT / "runs").glob("EXP-038-R*/rows.json")) if "COMPLETED" in (p.parent / "run_metadata.json").read_text(encoding="utf-8") for r in json.loads(p.read_text(encoding="utf-8"))]
    ways, draws = list(R[0]["advised"]), sorted({r["draw"] for r in R})
    group = lambda c: "both" if CASES[c][0] == "both" else CASES[c][0] if CASES[c][0] in WANT and CASES[c][1] >= .6 else "none" if c == "none" else "broken"
    scored = [c for c in CASES if answer(c, 0) is not None and not c.endswith(" 60")]
    right = lambda w, c, k=None: float(np.mean([r["advised"][w] == answer(c, r["half"]) for r in R if r["case"] == c and (k is None or r["draw"] == k)]))
    S = {w: np.array([np.mean([right(w, c, k) for c in scored]) for k in draws]) for w in ways}
    boot, out = np.random.default_rng(38).integers(0, len(draws), (20000, len(draws))), {"label": "SYNTHETIC, exploratory", "draws": len(draws), "cases_scored": scored}
    out["score"] = {w: float(S[w].mean()) for w in ways}
    out["difference"] = {w: [float((S["rambu"] - S[w]).mean()), *map(float, np.quantile((S["rambu"] - S[w])[boot].mean(1), [.025 / 6, 1 - .025 / 6]))] for w in ways if w != "rambu"}
    out["by_group"] = {w: {g: float(np.mean([right(w, c) for c in scored if group(c) == g])) for g in ("none", "sentiment", "volatility", "both", "broken")} for w in ways}
    out["by_case"] = {w: {c: right(w, c) if answer(c, 0) is not None else None for c in CASES} for w in ways}
    out["anything_advised"] = {w: {c: float(np.mean([bool(r["advised"][w]) for r in R if r["case"] == c])) for c in CASES} for w in ways}
    out["N1"] = {"holds": all(v[1] > 0 for v in out["difference"].values()), "not_beaten": [w for w, v in out["difference"].items() if v[1] <= 0]}
    out["N2"] = {"holds": out["anything_advised"]["rambu"]["none"] <= .1, "any": out["anything_advised"]["rambu"]["none"]}
    (E.ROOT / "results/rambu_rivals.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1:2] == ["rules"]:
        rules()
        sys.exit()
    cfg, out, t0 = json.loads(Path(os.environ["RW_CONFIG"]).read_text(encoding="utf-8")), Path(os.environ["RW_RUN_DIR"]), time.time()
    S = json.loads(SETTINGS.read_text(encoding="utf-8"))["settings"]["rf"]
    jobs, rows = [(c, k, h, S) for k in cfg["draws"] for c in CASES for h in range(6)], []
    with ProcessPoolExecutor(cfg["workers"]) as ex:
        for r in ex.map(work, jobs):
            rows.append(r)
            if len(rows) % 63 == 0:
                print(len(rows), "of", len(jobs), f"{time.time() - t0:.0f} s", flush=True)
    (out / "rows.json").write_text(json.dumps(rows), encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps({"metrics": {"rows": len(rows), "seconds": time.time() - t0}}), encoding="utf-8")

"""EXP-056 (SYNTHETIC): the rivals asked for in the review, on draws 391 to 410, and the time of all methods in one session. Plan: 05_methodology/rambu_covariate_plan.md, section 42, rules T1 and T2.
RAMBU v5 and the nonlinear Granger test on the same draws are read from EXP-054. Outside a run: rivals_new.py rules"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import chi2

import engine as E
import nonlinear_granger as N
import rambu_ablation as A
import rambu_sota as S
import rambu_v5 as R5
from rambu_v3_test import ALL, KNOWN, MAIN
from rambu_v4_test import answer, limit
from spectral_pilot import rank

DRAWS = range(391, 411)


def information(y, x, before):
    """Transfer entropy in nats: what the group x of yesterday tells about the direction y beyond `before` (the direction of yesterday, with or without the group of the other covariate). Integer codes."""
    c = np.zeros((2, 3, before.max() + 1))
    np.add.at(c, (y, x, before), 1)
    full, part = c / np.maximum(c.sum(0), 1), c.sum(1) / np.maximum(c.sum((0, 1)), 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(np.nansum(c * np.log(full / part[:, None])) / len(y))


def transfer(ret, cov):
    """p value per covariate: three equal groups of ranks, one past day, 2 n TE against chi-squared (Barnett and Bossomaier 2012); asked alone and beyond the other covariate (conditional form), the smaller p counts."""
    d = (ret > 0).astype(int)
    g = {k: (3 * (rank(cov[k][None])[0] + .5)).astype(int) for k in MAIN}
    y, was = d[1:], d[:-1]
    p = lambda x, before, states: float(chi2.sf(2 * len(y) * information(y, x[:-1], before), 2 * states))
    return {k: min(p(g[k], was, 2), p(g[k], was + 2 * g[o][:-1], 6)) for k, o in zip(MAIN, MAIN[::-1])}


def work(job):
    what, case, draw, half, settings = job
    ret, cov = S.series(case, draw, half)
    row = {"case": case, "draw": draw, "half": half}
    if what == "maps":
        return row | {"M2": A.maps(ret, cov, draw * 10 + half, "M2")}
    return row | {"tests": {"transfer entropy": transfer(ret, cov)} | S.tests(ret, cov, draw * 10 + half, settings, ("granger_product",))}


def clock(case, draw, i, settings):
    ret, cov = S.series(case, draw, i % 6)
    ways = {"RAMBU": lambda: R5.assess(ret, cov), "linear Granger, published": lambda: S.tests(ret, cov, i, settings, ("granger",)), "linear Granger, adapted": lambda: S.tests(ret, cov, i, settings, ("granger_product",)),
            "nonlinear Granger, published": lambda: N.assess(ret, cov, **N.VERSIONS["P1"]), "nonlinear Granger, adapted": lambda: N.assess(ret, cov, **N.VERSIONS["P3"]), "transfer entropy": lambda: transfer(ret, cov),
            "MAPS, published": lambda: A.maps(ret, cov, i, "M1"), "MAPS, adapted": lambda: A.maps(ret, cov, i, "M2"), "forest with and without": lambda: S.tests(ret, cov, i, settings, ("with_without_rf",))}
    out, names = {}, list(ways)
    for w in names[i % len(names):] + names[:i % len(names)]:
        t = time.perf_counter()
        ways[w]()
        out[w] = 1000 * (time.perf_counter() - t)
    return out


def rules():
    new, old, maps = A.read("EXP-056"), A.read("EXP-054"), A.read("EXP-040")
    c, v = list(new["calibrate"].values()), {k: r | new["maps"][k] for k, r in new["evaluate"].items()}
    assert len(c) == 1200 and len(v) == len(DRAWS) * len(ALL) * 6, (len(c), len(v))
    old_c, old_v = list(old["calibrate"].values()), old["evaluate"]
    lim = {"RAMBU": limit(old_c, "v5"), "nonlinear Granger": S.level(old_c, "P3"), "MAPS": A.calibrated(list(maps["calibrate"].values()), "M2"), "linear Granger": S.level(c, "granger_product"), "transfer entropy": S.level(c, "transfer entropy")}

    def say(w, k):
        if w == "RAMBU":
            return sorted(q for q in old_v[k]["advice"]["v5"][lim[w]].split("+") if q)
        if w == "MAPS":
            return A.advice(v[k], "M2", lim[w])
        r, n = (old_v[k], "P3") if w == "nonlinear Granger" else (v[k], {"linear Granger": "granger_product"}.get(w, w))
        return sorted(q for q, p in r["tests"][n].items() if p <= lim[w])
    T = {w: {q: np.array([np.mean([say(w, (q, k, h)) == sorted(answer(q, h)) for h in range(6)]) for k in DRAWS]) for q in ALL} for w in lim}
    fresh = [q for q in ALL if q not in A.SCORED]
    kinds = {**{g: q for g, q in A.GROUPS.items() if not g.startswith("broken")}, **{q: [q] for q in A.GROUPS["broken"]}, "new shapes": fresh}
    G = {"22 cases": A.SCORED, "all 30 cases": ALL, **kinds} | {q: [q] for q in fresh}
    T_equal = {w: np.mean([A.over(T, w, q) for q in kinds.values()], 0) for w in T}
    show = lambda x: [round(100 * float(x.mean()), 1), round(100 * float(x.std(ddof=1)), 1)]
    wrong = {w: {n: round(100 * float(np.mean([f(set(say(w, k)), set(answer(k[0], k[2]))) for k in v])), 1) for n, f in
                 {"useless covariate advised": lambda s, a: bool(s - a), "useful covariate missed": lambda s, a: bool(a - s)}.items()} for w in lim}
    rivals = [w for w in T if w != "RAMBU"]
    out = {"label": "SYNTHETIC, exploratory; 20 draws not used to develop RAMBU; mean and sd over draws", "table": {w: {g: show(A.over(T, w, q)) for g, q in G.items()} | {"every kind equal": show(T_equal[w])} for w in T},
           "RAMBU minus, corrected for 4": {w: {g: A.gap(A.over(T, "RAMBU", q), A.over(T, w, q), 4) for g, q in (("22 cases", A.SCORED), ("all 30 cases", ALL))} | {"every kind equal": A.gap(T_equal["RAMBU"], T_equal[w], 4)} for w in rivals},
           "RAMBU minus, 95%": {w: {g: A.gap(A.over(T, "RAMBU", q), A.over(T, w, q), 1) for g, q in G.items()} for w in rivals}, "half-years with this mistake, %": wrong,
           "false advice, no hint": {w: round(100 * float(np.mean([bool(say(w, k)) for k in v if k[0] == "none"])), 1) for w in lim}, "limits": {w: float(x) for w, x in lim.items()},
           "ms, median and quartiles": {w: np.percentile([r["ms"][w] for r in new["time"].values()], [50, 25, 75]).round(1).tolist() for w in next(iter(new["time"].values()))["ms"]}}
    out["T1"] = all(out["RAMBU minus, corrected for 4"][w]["22 cases"][1] > 0 for w in rivals)
    out["T2"] = all(out["RAMBU minus, corrected for 4"][w]["every kind equal"][1] > 0 for w in rivals)
    (E.ROOT / "results/rivals_new.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("T1", out["T1"], "T2", out["T2"])
    for k in ("table", "RAMBU minus, corrected for 4", "half-years with this mistake, %", "false advice, no hint", "limits", "ms, median and quartiles"):
        print(k)
        for w, x in out[k].items():
            print("  ", w, x)


if __name__ == "__main__":
    if sys.argv[1:] == ["rules"]:
        rules()
        sys.exit()
    from rambu_choice import SETTINGS
    cfg, out, t0, rows = json.loads(Path(os.environ["RW_CONFIG"]).read_text(encoding="utf-8")), Path(os.environ["RW_RUN_DIR"]), time.time(), []
    settings = json.loads(SETTINGS.read_text(encoding="utf-8"))["settings"]["rf"]
    if cfg["what"] == "time":
        clock("none", 1, 0, settings)  # warm-up, not kept
        rows = [{"part": "time", "case": c, "draw": k, "half": i % 6, "ms": clock(c, k, i, settings)} for i, (c, k) in enumerate((c, k) for k in cfg["draws"] for c in KNOWN)]
    else:
        with ProcessPoolExecutor(cfg["workers"]) as ex:
            for q in cfg["parts"]:
                jobs = [(cfg["what"], c, k, h, settings) for k in range(*q["draws"]) for c in (["none"] if q["cases"] == "none" else ALL) for h in range(6)]
                rows += [{"part": q["part"]} | r for r in ex.map(work, jobs, chunksize=10)]
                print(q["part"], len(jobs), f"{time.time() - t0:.0f} s", flush=True)
    (out / "rows.json").write_text(json.dumps(rows), encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps({"metrics": {"rows": len(rows), "seconds": time.time() - t0}}), encoding="utf-8")

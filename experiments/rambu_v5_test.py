"""EXP-048 (SYNTHETIC): RAMBU v5 against v4 on new draws, and its advice per group of Darts models on new forecasts. Plan: 05_methodology/rambu_covariate_plan.md, sections 36 and 36b, rules V1 to V3.
Forecasts are made by strength_test.py (EXP-049). Outside a run: rambu_v5_test.py rules"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from scipy.stats import chi2

import engine as E
import rambu_ablation as A
import rambu_v4 as Z
import rambu_v5 as R5
import v5_weak as H
from rambu3 import L, lags
from rambu_choice import TRAINED
from rambu_v3_test import ALL, MAIN
from rambu_v4_test import GRID, advice, limit, report
from rambu_v4_test import path as path4
from spectral_pilot import CHANNELS, channels
from strength_test import APART, interval
from two_covariates import CASES, LINKED, make

USUAL = R5.ALPHA / 5
GROUPS = {"linear": ["linear"], "trees": ["rf", "xgb"], "recurrent and attention": ["lstm", "tft"], "dense": ["tide", "nbeats"]}
FROM = {"linear": .01, "trees": .02, "recurrent and attention": .04, "dense": .24}  # plan 35b and 35c, learned on draws 1 to 10
WEAK = [c for c in CASES if c not in ALL]  # hints of 55%: forecast in EXP-049, not among the 30 cases; their advice is EXP-048-R002
LATE = {"two days back": partial(H.hint, delay=1), "three days back": partial(H.hint, delay=2)}


def path5(ret, cov):
    """Everything rambu_v5.assess can answer, for any limit: order of the covariates, and the pair after none, one or two of them."""
    y, O = np.sign(ret), channels(ret)
    Q = np.linalg.qr(np.column_stack([np.ones(len(y) - L), lags(np.stack([O[c][0] for c in CHANNELS] + [y]))]))[0]
    e = y[L:] - Q @ (Q.T @ y[L:])
    X = {(k, 1): R5.shapes(c, 1) for k, c in cov.items()} | {(k, 2): np.column_stack([R5.shapes(c, d) for d in range(2, L + 1)]) for k, c in cov.items()}
    a, b = (X[k, 1] for k in cov)
    pair = np.column_stack([a[:, i] * b[:, j] for i in range(R5.K) for j in range(R5.K) if (i + 1) * (j + 1) <= R5.K])

    def ask(F):
        U = R5.clean(F, Q)
        s = U.T @ e
        return float(chi2.sf((len(e) - Q.shape[1]) * float(s @ s / (e @ e)), U.shape[1])), U @ s
    steps, pairs = [], []
    while True:
        p, g = ask(pair)
        pairs.append((p, R5.gone(e, g) is None))
        if not X:
            return steps, pairs
        T = {q: ask(F) for q, F in X.items()}
        q = min(T, key=lambda k: T[k][0])
        t = R5.gone(e, T[q][1])
        steps.append((q[0], T[q][0], t is None))
        U = R5.clean(X[q] if t is None else np.column_stack([X[q], X[q] * (np.arange(len(e)) >= t)[:, None]]), Q)
        Q, e = np.column_stack([Q, U]), e - U @ (U.T @ e)
        X = {k: F for k, F in X.items() if k[0] != q[0]}


def work(job):
    part, case, draw, half = job
    if part == "late":
        ret, cov = LATE[case](np.random.default_rng([5600, draw]), 731)
    else:
        d = make(case, draw)
        a, b, _ = E.refits(d["days"])[half]
        ret, cov = d["ret"][a:b], {k: d[k][a:b] for k in MAIN}
    s4, s5, x = path4(ret, cov), path5(ret, cov), R5.assess(ret, cov)
    say = {"v4": [advice(*s4, c * Z.LIMIT) for c in GRID], "v5": [advice(*s5, c * USUAL) for c in GRID]}
    assert say["v5"][-1] == x["advised"], job
    return {"part": part, "case": case, "draw": draw, "half": half, "advice": {w: ["+".join(q) for q in v] for w, v in say.items()}, "S": x["strength"]}


def gain(R, models, use):
    """Mean gain of the models over the random walk in %, per draw, over the used half-years (as in group_pilot.py)."""
    out = []
    for k in sorted({r["draw"] for r in R}):
        u = [r for r in R if r["draw"] == k and use(r)]
        if u:
            out.append(100 * np.mean([sum(r["walk"] - r["error"][m] for r in u) for m in models]) / sum(r["walk"] for r in u))
    return out


def rules():
    R = A.read("EXP-048")
    assert {k: len(v) for k, v in R.items()} == {"calibrate": 1200, "evaluate": 60 * 6 * len(ALL), "linked": 60 * 6 * len(LINKED), "late": 800, "weak": 10 * 6 * len(WEAK)}, {k: len(v) for k, v in R.items()}
    out, W = {"label": "SYNTHETIC, exploratory; 60 new draws, mean and standard deviation"}, ("v4", "v5")
    lim = {w: limit(list(R["calibrate"].values()), w) for w in W}
    for name, q in {"calibrated": lim, "usual limits": dict.fromkeys(W, len(GRID) - 1)}.items():
        out[name] = {}
        for part, cases in (("evaluate", ALL), ("linked", list(LINKED))):
            T, table, parts = report(R[part], q, cases)
            out[name][part] = {"table": table, "v5 minus v4": {g: A.gap(A.over(T, "v5", c), A.over(T, "v4", c), 1) for g, c in parts.items()}}
        out[name]["late, % right"] = {c: {w: round(100 * float(np.mean([r["advice"][w][q[w]] == "sent" for k, r in R["late"].items() if k[0] == c])), 1) for w in W} for c in LATE}
    false = {w: round(100 * float(np.mean([bool(r["advice"][w][-1]) for r in R["calibrate"].values()])), 2) for w in W}
    F = []
    for p in sorted((E.ROOT / "runs").glob("EXP-049-R*/rows.json")):
        F += json.loads(p.read_text(encoding="utf-8")) if "COMPLETED" in (p.parent / "run_metadata.json").read_text(encoding="utf-8") else []
    assert len(F) == 10 * 6 * len(CASES) and all(set(TRAINED) <= set(r["error"]) for r in F), len(F)
    F = [{**r, "S": v["S"], "use": bool(v["advice"]["v5"][-1])} for r in F if r["case"] != APART for v in [R["weak" if r["case"] in WEAK else "evaluate"][r["case"], r["draw"], r["half"]]]]
    say = lambda m, use, n=3: interval(gain(F, m, use), n)
    above = {g: say(m, lambda r: r["use"] and r["S"] > FROM[g]) for g, m in GROUPS.items()}
    without = {g: say(m, lambda r: not r["use"]) for g, m in GROUPS.items()}
    out["groups"] = {"above the limit": above, "without advice": without, "advised, below the limit": {g: say(m, lambda r: r["use"] and r["S"] <= FROM[g], 1) for g, m in GROUPS.items() if sum(r["use"] and r["S"] <= FROM[g] for r in F) > 5 and len(gain(F, m, lambda r: r["use"] and r["S"] <= FROM[g])) > 2},
                     "half-years above": {g: sum(r["use"] and r["S"] > FROM[g] for r in F) for g in GROUPS}, "half-years without advice": sum(not r["use"] for r in F), "half-years": len(F)}
    v1 = out["calibrated"]["evaluate"]["v5 minus v4"]["all"]
    out["rules"] = {"V1": {"v5 minus v4": v1, "holds": v1[1] > -2}, "V2": {"false advice %": false, "holds": false["v5"] <= 7},
                    "V3": {"holds": all(above[g][1] > 0 for g in list(GROUPS)[:3]) and all(v[1] <= 0 for v in without.values())}}
    (E.ROOT / "results/rambu_v5.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out["rules"]))
    print(json.dumps(out["groups"]))
    for name in ("calibrated", "usual limits"):
        print(name, out[name]["late, % right"])
        for p in ("evaluate", "linked"):
            q = out[name][p]
            for g, m in q["v5 minus v4"].items():
                print("  ", g, q["table"]["v4"][g], q["table"]["v5"][g], m)


if __name__ == "__main__":
    if sys.argv[1:2] == ["rules"]:
        rules()
        sys.exit()
    cfg, out, t0 = json.loads(Path(os.environ["RW_CONFIG"]).read_text(encoding="utf-8")), Path(os.environ["RW_RUN_DIR"]), time.time()
    cases = {"calibrate": ["none"], "evaluate": ALL, "linked": list(LINKED), "late": list(LATE), "weak": WEAK}
    jobs = [(p, c, k, h) for p, (a, b) in cfg["draws"].items() for k in range(a, b) for c in cases[p] for h in (range(1) if p == "late" else range(6))]
    with ProcessPoolExecutor(cfg["workers"]) as ex:
        rows = list(ex.map(work, jobs, chunksize=20))
    (out / "rows.json").write_text(json.dumps(rows), encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps({"metrics": {"rows": len(rows), "seconds": time.time() - t0}}), encoding="utf-8")

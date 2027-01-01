"""EXP-044 (SYNTHETIC): RAMBU v4 against v3 and v2, with ablations; computing time in a separate run. Plan: 05_methodology/rambu_covariate_plan.md, sections 30 and 30b, rules J1 to J4. Outside a run: rambu_v4_test.py rules"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import engine as E
import rambu_ablation as A
import rambu_v2 as V
import rambu_v3 as W
import rambu_v4 as Z
from rambu_v3_test import ALL, FACTORS, GROUPS, KNOWN, MAIN
from rambu_v3_test import answer as before
from two_covariates import LINKED, SHAPES, make

VARIANTS = {"v4": {}, "equal weights": {"equal": True}, "no other shapes": {"drop": "other shape"}, "no older days": {"drop": "older days"}, "no pair": {"pair": False}, "no check over time": {"check": False}, "first version": {"first": True}}
GRID = (*FACTORS, 1.)
answer = lambda case, half: ["sent"] if case in LINKED else before(case, half)


def path(ret, cov, equal=False, drop=None, pair=True, check=True, first=False):
    """Everything assess can answer, for any limit: the order of the covariates, and the pair after none, one or two of them."""
    keep = Z.SIMPLE_FIRST, Z.WHOLE, Z.CHANGED
    Z.SIMPLE_FIRST, Z.WHOLE, Z.CHANGED = not equal, not first, not first
    Q, y, C = Z.start(ret, cov)
    C = {k: {b: F for b, F in q.items() if b != drop} for k, q in C.items()}
    left, e, steps, pairs = list(cov), y - Q @ (Q.T @ y), [], []

    def best(todo):
        T, p = Z.table(todo, C, e, Q)
        k = min(todo, key=p.get)
        F = min(T[k].values(), key=lambda t: t[0])[2]
        return k, p[k], F, Z.holds(e, F) if check else "holds"
    while True:
        q = best(["both"]) if pair else (0, 1., 0, "")
        pairs.append((q[1], q[3] == "holds"))
        if not left:
            break
        k, p, F, state = best(left)
        steps.append((k, p, state == "holds"))
        Q, e = Z.settle(Q, e, C[k], F, state)
        left = [q for q in left if q != k]
    Z.SIMPLE_FIRST, Z.WHOLE, Z.CHANGED = keep
    return steps, pairs


def advice(steps, pairs, limit):
    n = next((i for i, s in enumerate(steps) if s[1] >= limit), len(steps))
    if pairs[n][0] < limit and pairs[n][1]:
        return sorted(k for k, _, _ in steps)
    return sorted(k for k, _, ok in steps[:n] if ok)


def work(job):
    case, draw, half = job
    d = make(case, draw)
    a, b, _ = E.refits(d["days"])[half]
    ret, cov = d["ret"][a:b], {k: d[k][a:b] for k in MAIN}
    row = {"case": case, "draw": draw, "half": half, "search": {"v2": [{k: q[k] for k in ("key", "p", "ok")} for q in V.search(ret, cov, 1.01)[0]]}}
    x = W.Rambu(ret, cov)
    row["advice"] = {"v3": ["+".join(x.advise(c)[0]) for c in GRID]}
    for n, o in VARIANTS.items():
        s = path(ret, cov, **o)
        row["advice"][n] = ["+".join(advice(*s, c * Z.LIMIT)) for c in GRID]
    row["detail"] = Z.assess(ret, cov)["detail"]
    return row


def clock(case, draw, turn):
    """Milliseconds of one full answer, the three versions in turning order, one process."""
    d = make(case, draw)
    a, b, _ = E.refits(d["days"])[draw % 6]
    ret, cov, out = d["ret"][a:b], {k: d[k][a:b] for k in MAIN}, {}
    ways = [("v2", lambda: V.assess(ret, cov)), ("v3", lambda: W.Rambu(ret, cov).advise()), ("v4", lambda: Z.assess(ret, cov))]
    for n, f in ways[turn % 3:] + ways[:turn % 3]:
        t = time.perf_counter()
        f()
        out[n] = 1000 * (time.perf_counter() - t)
    return out


def limit(rows, way):
    share = np.array([[bool(q) for q in r["advice"][way][:-1]] for r in rows]).mean(0)
    return int(np.flatnonzero(np.maximum.accumulate(share) <= .05)[-1])


def report(ev, lim, cases=ALL):
    draws, split = sorted({k[1] for k in ev}), lambda s: s.split("+") if s else []
    say = lambda r, w, q: A.advice(r, "v2", q) if w == "v2" else split(r["advice"][w][q])
    T = {w: {c: np.array([np.mean([say(ev[c, k, h], w, q) == answer(c, h) for h in range(6)]) for k in draws]) for c in cases} for w, q in lim.items()}

    def show(w, c):
        x = 100 * A.over(T, w, c)
        return [round(float(x.mean()), 1), round(float(x.std(ddof=1)), 1)]
    parts = {"all": ALL, "known": KNOWN, "new shapes": list(SHAPES), "vanished": ["vanished"]} | GROUPS if cases is ALL else {"linked": cases} | {f"linked {r}": [f"linked {r} 60", f"linked {r} 70"] for r in (.5, .8)}
    return T, {w: {"limit": round(float(GRID[q]), 3) if w != "v2" else q} | {g: show(w, c) for g, c in parts.items()} | {"per case": {c: show(w, [c]) for c in cases}} for w, q in lim.items()}, parts


if __name__ == "__main__":
    if sys.argv[1:2] == ["rules"]:
        P = {}
        for f in sorted((E.ROOT / "runs").glob("EXP-044-R*/rows.json")):
            for r in json.loads(f.read_text(encoding="utf-8")):
                P.setdefault(r["part"], []).append(r)
        assert len(P["calibrate"]) == 1200 and len(P["evaluate"]) == len(P["beside maps"]) == 180 * len(ALL) and len(P["linked"]) == 720 and len(P["time"]) == 180, {k: len(v) for k, v in P.items()}
        key = lambda rows: {(r["case"], r["draw"], r["half"]): r for r in rows}
        lim = {"v2": A.calibrated(P["calibrate"], "v2")} | {w: limit(P["calibrate"], w) for w in ("v3", *VARIANTS)}
        T, table, parts = report(key(P["evaluate"]), lim)
        TL, linked, pl = report(key(P["linked"]), lim, list(LINKED))
        j4 = {w: {g: A.gap(A.over(TL, "v4", c), A.over(TL, w, c), 1) for g, c in pl.items()} for w in lim if w != "v4"}
        _, usual, _ = report(key(P["evaluate"]), {"v2": V.LIMIT} | {w: len(GRID) - 1 for w in ("v3", *VARIANTS)})
        ms = {w: np.array([r[w] for r in P["time"]]) for w in ("v2", "v3", "v4")}
        minus = {w: {g: A.gap(A.over(T, "v4", c), A.over(T, w, c), 1) for g, c in parts.items()} for w in lim if w != "v4"}
        j1, j2, ratio = minus["v3"]["all"], minus["v2"]["known"], float(np.median(ms["v4"]) / np.median(ms["v3"]))
        out = {"label": "SYNTHETIC, exploratory; mean and standard deviation over 30 draws", "rules": {"J1": {"v4 minus v3, 30 cases": j1, "holds": j1[1] > -2}, "J2": {"v4 minus v2, known cases": j2, "holds": j2[1] > -2}, "J3": {"time of v4 over v3": round(ratio, 2), "holds": ratio <= .5}, "J4": {"v4 minus v3, linked cases": j4["v3"]["linked"], "holds": j4["v3"]["linked"][1] > -2}},
               "ms, median and quartiles": {w: np.percentile(v, [50, 25, 75]).round(2).tolist() for w, v in ms.items()}, "calibrated": table, "usual limits": usual, "v4 minus": minus, "linked": linked, "v4 minus, linked": j4, "draws of EXP-042, described only": report(key(P["beside maps"]), lim)[1]}
        (E.ROOT / "results/rambu_v4.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
        print(json.dumps(out["rules"]), out["ms, median and quartiles"])
        for w, q in table.items():
            print(w, {k: v for k, v in q.items() if k != "per case"}, {k: v for k, v in linked[w].items() if k != "limit"})
        sys.exit()
    cfg, out, t0, rows = json.loads(Path(os.environ["RW_CONFIG"]).read_text(encoding="utf-8")), Path(os.environ["RW_RUN_DIR"]), time.time(), []
    for q in cfg["parts"]:
        cases = {"calibrate": ["none"], "linked": list(LINKED)}.get(q["part"], ALL)
        if q["part"] == "time":
            jobs = [(c, k) for k in range(*q["draws"]) for c in cases]
            for c, k in jobs[:6]:
                clock(c, k, 0)  # warm-up, not kept
            rows += [{"part": "time", "case": c, "draw": k} | clock(c, k, i) for i, (c, k) in enumerate(jobs)]
            continue
        jobs = [(c, k, h) for k in range(*q["draws"]) for c in cases for h in range(6)]
        with ProcessPoolExecutor(cfg["workers"]) as ex:
            rows += [{"part": q["part"]} | r for r in ex.map(work, jobs, chunksize=8)]
        print(q["part"], len(jobs), f"{time.time() - t0:.0f} s", flush=True)
    (out / "rows.json").write_text(json.dumps(rows), encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps({"metrics": {"rows": len(rows), "seconds": time.time() - t0}}), encoding="utf-8")

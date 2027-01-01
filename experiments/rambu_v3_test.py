"""EXP-042 (SYNTHETIC): RAMBU v3 against v2 and adapted MAPS, new shapes included. Plan: 05_methodology/rambu_covariate_plan.md, section 29, rules H1 to H3. Outside a run: rambu_v3_test.py rules"""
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
from two_covariates import CASES, SHAPES, make

MAIN = ("sent", "lvol")
FACTORS = np.geomspace(.05, 40, 41)
ALL = [*A.SCORED, *SHAPES]
KNOWN = [c for c in A.SCORED if c not in A.GROUPS["unforeseen shape"]]
GROUPS = A.GROUPS | {n: [f"{n} 60", f"{n} 70"] for n in ("two islands", "skewed wave", "local", "extreme with volatility")}


def answer(case, half):
    if case in SHAPES:
        return ["lvol", "sent"] if SHAPES[case][0] == "mixed" else ["sent"]
    return A.answer(case, half)


def work(job):
    case, draw, half, methods, copies = job
    d = make(case, draw)
    a, b, _ = E.refits(d["days"])[half]
    ret, cov, row = d["ret"][a:b], {k: d[k][a:b] for k in MAIN}, {"case": case, "draw": draw, "half": half}
    if "rambu" in methods:
        found, first = V.search(ret, cov, 1.01)
        row["search"] = {"v2": [{k: q[k] for k in ("key", "p", "ok")} for q in found]}
        row["advice"], row["strength"] = {}, max(first["strength"].values())
        for n, o in W.VARIANTS.items():
            x = W.Rambu(ret, cov, **o)
            row["advice"][n] = ["+".join(x.advise(c)[0]) for c in (*FACTORS, 1.)]
            if n == "v3":
                row["bits"], row["reasons"] = x.bits(), W.assess(ret, cov)["reasons"]
    if "M2" in methods:
        row["M2"] = A.maps(ret, cov, draw * 10 + half, "M2", copies)
    return row


def limit(rows, way):
    """Column with the largest factor that advises something in at most 5% of the half-years without a hint, all smaller factors included."""
    share = np.array([[bool(q) for q in r["advice"][way][:-1]] for r in rows]).mean(0)
    good = np.flatnonzero(np.maximum.accumulate(share) <= .05)
    return int(good[-1])


def judge(cal, ev):
    draws = sorted({k[1] for k in ev})
    lim = {"v2": A.calibrated(cal, "v2"), "M2": A.calibrated(cal, "M2")} | {w: limit(cal, w) for w in W.VARIANTS}
    split = lambda s: s.split("+") if s else []
    say = lambda r, w, q: split(r["advice"][w][q]) if w in W.VARIANTS else A.advice(r, w, q)

    def report(lim):
        T = {w: {c: np.array([np.mean([say(ev[c, k, h], w, q) == answer(c, h) for h in range(6)]) for k in draws]) for c in ALL} for w, q in lim.items()}
        mean = lambda w, c: round(100 * float(A.over(T, w, c).mean()), 1)
        return T, {w: {"limit": lim[w] if w not in W.VARIANTS else round(float((*FACTORS, 1.)[lim[w]]), 3), "all": mean(w, ALL), "known": mean(w, KNOWN), "new shapes": mean(w, list(SHAPES))} | {g: mean(w, c) for g, c in GROUPS.items()} | {"per case": {c: mean(w, [c]) for c in ALL}} for w in lim}
    T, table = report(lim)
    usual = report({"v2": V.LIMIT, "M2": .025} | {w: -1 for w in W.VARIANTS})[1]
    g = lambda w, c, tests=1: A.gap(A.over(T, "v3", c), A.over(T, w, c), tests)
    out = {"label": "SYNTHETIC, exploratory", "draws": len(draws), "advised without a hint, calibration": {w: round(100 * float(np.mean([bool(say(r, w, q)) for r in cal])), 1) for w, q in lim.items()}, "calibrated": table, "usual limits": usual}
    out["v3 minus"] = {w: {"all": g(w, ALL), "known": g(w, KNOWN), "new shapes": g(w, list(SHAPES))} | {n: g(w, c) for n, c in GROUPS.items()} for w in lim if w != "v3"}
    H = {"H1": g("v2", list(SHAPES)), "H2": g("v2", KNOWN), "H3": g("M2", ALL)}
    out["rules"] = {"H1": {"v3 minus v2": H["H1"], "holds": H["H1"][1] > 0}, "H2": {"v3 minus v2": H["H2"], "holds": H["H2"][1] > -2}, "H3": {"v3 minus M2": H["H3"], "holds": H["H3"][1] > 0}}
    return out


if __name__ == "__main__":
    if sys.argv[1:2] == ["rules"]:
        R = A.read("EXP-042")
        cal, ev = list(R["calibrate"].values()), R["evaluate"]
        assert len(cal) == 1200 and len(ev) == 30 * 6 * len(ALL) and all({"advice", "M2"} <= set(r) for r in [*cal, *ev.values()]), (len(cal), len(ev))
        out = judge(cal, ev)
        (E.ROOT / "results/rambu_v3.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
        print(json.dumps({k: out[k] for k in ("rules", "advised without a hint, calibration")}))
        for w, q in out["calibrated"].items():
            print(w, {k: v for k, v in q.items() if k != "per case"})
        sys.exit()
    cfg, out, t0 = json.loads(Path(os.environ["RW_CONFIG"]).read_text(encoding="utf-8")), Path(os.environ["RW_RUN_DIR"]), time.time()
    jobs = [(q["part"], (c, k, h, cfg["methods"], q.get("copies", A.COPIES))) for q in cfg["parts"] for k in range(*q["draws"]) for c in {"calibrate": ["none"], "evaluate": ALL, "strength": list(CASES)}[q["part"]] for h in range(6)]
    rows = []
    with ProcessPoolExecutor(cfg["workers"]) as ex:
        for (part, _), r in zip(jobs, ex.map(work, [j for _, j in jobs], chunksize=4)):
            rows.append({"part": part} | r)
            if len(rows) % 300 == 0:
                print(len(rows), "of", len(jobs), f"{time.time() - t0:.0f} s", flush=True)
    (out / "rows.json").write_text(json.dumps(rows), encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps({"metrics": {"rows": len(rows), "seconds": time.time() - t0}}), encoding="utf-8")

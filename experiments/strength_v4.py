"""Strength limits for RAMBU v4 from stored forecasts (SYNTHETIC): learned on draws 1 to 10 (EXP-037), judged on draws 71 to 80 (EXP-041). Plan: 05_methodology/rambu_covariate_plan.md, section 31. No model is trained. Parts: learn, judge."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import engine as E
import rambu_v4 as Z
from rambu_choice import TRAINED
from strength_test import APART, MAIN, interval
from two_covariates import make

GRID, WIDTH = np.round(np.arange(0, .301, .01), 2), .04
FILE = E.ROOT / "results/rambu_v4_limits.json"


def measures(job):
    case, draw, half = job
    d = make(case, draw)
    a, b, _ = E.refits(d["days"])[half]
    A = Z.assess(d["ret"][a:b], {k: d[k][a:b] for k in MAIN})
    v = {k: x["profile"] for k, x in A["detail"].items()}
    total = {k: sum(s["strength"] for s in x.values()) for k, x in v.items()}
    return {"use": A["advised"], "clearest shape": max(s["strength"] for x in v.values() for s in x.values()), "strongest candidate": max(total.values()), "all candidates": sum(total.values()),
            "clear and valid shapes": sum(s["strength"] for k, x in v.items() if A["detail"][k]["use"] for s in x.values() if s["holds"] == "holds")}


def rows(exp):
    R = [r for p in sorted((E.ROOT / "runs").glob(exp + "-R*/rows.json")) for r in json.loads(p.read_text(encoding="utf-8")) if r.get("part", "forecast") == "forecast" and set(TRAINED) <= set(r["error"])]
    assert len(R) == 1260 == len({(r["case"], r["draw"], r["half"]) for r in R}), len(R)
    with ProcessPoolExecutor(6) as ex:
        return [r | m for r, m in zip(R, ex.map(measures, [(r["case"], r["draw"], r["half"]) for r in R], chunksize=20))]


def gain(R, m, use, whole=False):
    """Gain over the random walk in %, per draw; over the used half-years, or over all with the random walk elsewhere."""
    out = []
    for k in sorted({r["draw"] for r in R}):
        q = [r for r in R if r["draw"] == k]
        u = [r for r in q if use(r)]
        w = sum(r["walk"] for r in (q if whole else u))
        if w:
            out.append(100 * sum(r["walk"] - r["error"][m] for r in u) / w)
    return np.array(out)


def learn(R):
    each = lambda m: np.array([1 - r["error"][m] / r["walk"] for r in R])
    names = ["clearest shape", "strongest candidate", "all candidates", "clear and valid shapes"]
    fit = {n: {m: round(float(np.corrcoef([r[n] for r in R], each(m))[0, 1]), 2) for m in TRAINED} for n in names}
    fit["strength of v2 (section 28)"] = None
    best = max(names, key=lambda n: np.mean([fit[n][m] for m in ("linear", "rf", "xgb")]))
    limits, bands = {}, {}
    for m in TRAINED:
        limits[m] = None
        for lo in GRID:
            v = gain(R, m, lambda r: lo <= r[best] < lo + WIDTH and r["use"])
            bands.setdefault(m, {})[str(lo)] = interval(v) if len(v) > 5 else None
            if limits[m] is None and len(v) > 5 and interval(v)[1] > 0:
                limits[m] = float(lo)
    return {"correlation with the gain, draws 1-10": fit, "strength": best, "limits": limits, "bands of width .04, draws 1-10": bands, "no hint, 95% of the half-years below": round(float(np.quantile([r[best] for r in R if r["case"] == "none"], .95)), 3)}


if __name__ == "__main__":
    if sys.argv[1] == "learn":
        out = learn([r for r in rows("EXP-037") if r["case"] != APART])
        FILE.write_text(json.dumps({"label": "SYNTHETIC, exploratory; stored forecasts", "learned": out}, indent=1), encoding="utf-8")
        print(json.dumps({k: v for k, v in out.items() if k[:5] != "bands"}, indent=1))
        for m, b in out["bands of width .04, draws 1-10"].items():
            print(m, {k: (v[0], v[1]) for k, v in b.items() if v and float(k) in (0, .01, .02, .03, .04, .06, .08, .1, .15, .2, .25, .3)})
    if sys.argv[1] == "judge":
        LIMIT = {"linear": .02, "rf": .02, "xgb": .02, "lstm": .03, "tft": .05, "tide": .18, "nbeats": .30}
        S = json.loads(FILE.read_text(encoding="utf-8"))["learned"]["strength"]
        every = rows("EXP-041")
        R, n = [r for r in every if r["case"] != APART], len(TRAINED)
        use = lambda r: bool(r["use"])
        at = lambda m: lambda r: use(r) and r[S] >= LIMIT[m]
        K1, K2 = {m: interval(gain(R, m, at(m)), n) for m in TRAINED}, {m: interval(gain(R, m, lambda r: not use(r) or r[S] < .02), n) for m in TRAINED}
        more = {m: interval(gain(R, m, at(m), True) - gain(R, m, use, True)) for m in TRAINED}
        ways = {"always": lambda m: lambda r: True, "v2": lambda m: lambda r: bool(r["advised"]), "v4": lambda m: use, "v4 and limit": at}
        out = {"limits, frozen": LIMIT, "K1": K1, "K2": K2, "limit minus advice alone": more, "holds": {"K1": all(v[1] > 0 for v in K1.values()), "K1 per model": {m: v[1] > 0 for m, v in K1.items()}, "K2": all(v[1] <= 0 for v in K2.values()), "K3": more["rf"][1] > 0, "K4": all(more[m][1] > 0 for m in ("tide", "nbeats"))},
               "policies": {w: {m: interval(gain(R, m, f(m), True)) for m in TRAINED} for w, f in ways.items()}, "v4 minus v2": {m: interval(gain(R, m, use, True) - gain(R, m, ways["v2"](m), True)) for m in TRAINED}, "bands": {"no advice": {"half_years": sum(not use(r) for r in R)} | {m: interval(gain(R, m, lambda r: not use(r))) for m in TRAINED}}}
        edges = [0, .02, .04, .06, .08, .1, .14, .2, 9]
        for lo, hi in zip(edges, edges[1:]):
            f = lambda r: use(r) and lo <= r[S] < hi
            out["bands"][f"{lo}-{hi}"] = {"half_years": sum(map(f, R))} | {m: interval(v) for m in TRAINED if len(v := gain(R, m, f)) > 2}
        full = json.loads(FILE.read_text(encoding="utf-8")) | {"judged on draws 71-80": out}
        FILE.write_text(json.dumps(full, indent=1), encoding="utf-8")
        print(json.dumps({k: v for k, v in out.items() if k != "bands"}, indent=0).replace("\n", " "))
        M = ["linear", "rf", "xgb", "lstm", "tft", "tide", "nbeats"]
        for b, q in out["bands"].items():
            print("|", b, "|", q["half_years"], "|", " | ".join(f"{q[m][0]:.1f}" + "*" * (q[m][1] > 0) if m in q else "-" for m in M), "|")

"""PILOT (SYNTHETIC, stored forecasts already used before): advice per group of Darts models, from the strength of RAMBU v5 (candidate). Learned on draws 1 to 10, looked at on 71 to 80. Strengths are kept in a file."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import engine as E
import rambu_v5 as R5
from rambu_choice import TRAINED
from strength_test import APART, MAIN, interval
from two_covariates import make

GROUPS = {"linear": ["linear"], "trees": ["rf", "xgb"], "recurrent and attention": ["lstm", "tft"], "dense deep": ["tide", "nbeats"], "deep, all four": ["lstm", "tft", "tide", "nbeats"]}
KEEP = Path(sys.argv[1])


def one(job):
    (case, draw), R = job
    d, out = make(case, draw), []
    for r in R:
        a, b, _ = E.refits(d["days"])[r["half"]]
        x = R5.assess(d["ret"][a:b], {k: d[k][a:b] for k in MAIN})
        out.append(r | {"use": x["advised"], "S": x["strength"]})
    return out


def rows(ex, exp):
    q = {}
    for p in sorted((E.ROOT / "runs").glob(exp + "-R*/rows.json")):
        for r in json.loads(p.read_text(encoding="utf-8")):
            if r.get("part", "forecast") == "forecast" and set(TRAINED) <= set(r["error"]) and r["case"] != APART:
                q.setdefault((r["case"], r["draw"]), []).append({k: r[k] for k in ("case", "draw", "half", "walk", "error")})
    return sum(ex.map(one, q.items()), [])


def gain(R, ms, use):
    """Mean gain of the group's models over the random walk in %, per draw, over the used half-years."""
    out = []
    for k in sorted({r["draw"] for r in R}):
        u = [r for r in R if r["draw"] == k and use(r)]
        if u:
            out.append(100 * np.mean([sum(r["walk"] - r["error"][m] for r in u) for m in ms]) / sum(r["walk"] for r in u))
    return np.array(out)


if __name__ == "__main__":
    if not KEEP.exists():
        with ProcessPoolExecutor(3) as ex:
            KEEP.write_text(json.dumps({"A": rows(ex, "EXP-037"), "B": rows(ex, "EXP-041")}, default=float), encoding="utf-8")
    D = json.loads(KEEP.read_text(encoding="utf-8"))
    A, B = D["A"], D["B"]
    say = lambda v: f"{v.mean():.1f} ({interval(v)[1]:.1f} to {interval(v)[2]:.1f})" if len(v) > 2 else "-"
    used = [r for r in A if r["use"]]
    cost = {g: -gain(A, m, lambda r: not r["use"]).mean() for g, m in GROUPS.items()}
    x = np.array([r["S"] for r in used])
    y = {g: np.array([100 * (1 - np.mean([r["error"][k] for k in m]) / r["walk"]) for r in used]) + cost[g] for g, m in GROUPS.items()}
    slope = {g: float(x @ v / (x @ x)) for g, v in y.items()}
    core = list(GROUPS)[:4]
    a = float(np.mean([slope[g] for g in core]))
    print("cost", {g: round(c, 2) for g, c in cost.items()}, "\nslope per group", {g: round(s, 1) for g, s in slope.items()}, "common", round(a, 1), "\nlimit, common slope", {g: round(c / a, 3) for g, c in cost.items()})
    for name, R in (("1-10", A), ("71-80", B)):
        print(name)
        for g, m in GROUPS.items():
            l = cost[g] / a
            print("  ", g, "| above", say(gain(R, m, lambda r: r["use"] and r["S"] >= l)), "| advised, below", say(gain(R, m, lambda r: r["use"] and r["S"] < l)), "| no advice", say(gain(R, m, lambda r: not r["use"])))
        for lo, hi in ((0, .03), (.03, .06), (.06, .1), (.1, .15), (.15, .2), (.2, .3), (.3, 9)):
            f = lambda r: r["use"] and lo <= r["S"] < hi
            q = [r for r in R if f(r)]
            best = [min(core, key=lambda g: np.mean([r["error"][k] for k in GROUPS[g]])) for r in q]
            print("  ", lo, hi, len(q), {g: say(gain(R, m, f)) for g, m in GROUPS.items()}, "| best group %", {g: round(100 * np.mean([b == g for b in best])) for g in core} if q else "")

"""EXP-041 (SYNTHETIC): from which strength is a model worth considering beside the random walk? Plan: 05_methodology/rambu_covariate_plan.md, section 28, rules G1 to G4, limits fixed there. Outside a run: strength_test.py rules"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import t as student

import engine as E
import rambu_v2 as V
from rambu_choice import SETTINGS, TRAINED, predict
from rambu_full import with_features
from two_covariates import CASES, make

MAIN = ("sent", "lvol")
START = {"linear": .04, "rf": .04, "xgb": .04, "lstm": .04, "tft": .06, "tide": .20, "nbeats": .20}
APART = "already in the price"


def work(job):
    import torch
    torch.set_num_threads(int(os.environ.get("E_THREADS", "1")))
    case, draw, half, models, S = job
    d = make(case, draw)
    a, b, e = E.refits(d["days"])[half]
    y = d["ret"][b:e]
    found, first = V.search(d["ret"][a:b], {k: d[k][a:b] for k in MAIN})
    advised, kept = V.choose(found, V.LIMIT)
    f, keep = with_features(d, kept, a, b) if kept else (d, list(MAIN))
    row = {"case": case, "draw": draw, "half": half, "advised": advised, "kept": [list(k) for k in kept], "found": len(found), "strength": max(first["strength"].values()), "days": len(y), "walk": float(abs(y).sum()), "error": {}}
    for m in models:
        row["error"][m] = float(abs(y - predict(f, m, S[m], keep, draw, a, b, e)).sum())
    return row


def interval(v, tests=1):
    v = np.asarray(v, float)
    h = student.ppf(1 - .025 / tests, len(v) - 1) * v.std(ddof=1) / len(v) ** .5
    return [round(float(x), 3) for x in (v.mean(), v.mean() - h, v.mean() + h)]


def judge(R):
    """Gains in % of the error of the random walk, per draw; following the advice 'random walk' gives gain zero."""
    A, R = [r for r in R if r["case"] == APART], [r for r in R if r["case"] != APART]
    draws = sorted({r["draw"] for r in R})

    def per_draw(m, use, rows=R, base="all"):
        out = []
        for k in draws:
            q = [r for r in rows if r["draw"] == k]
            u = [r for r in q if use(r)]
            walk = sum(r["walk"] for r in (q if base == "all" else u))
            if walk:
                out.append(100 * sum(r["walk"] - r["error"][m] for r in u) / walk)
        return np.array(out)
    v2 = lambda r: bool(r["advised"])
    strong = lambda m: lambda r: r["strength"] >= START[m]
    both = lambda m: lambda r: v2(r) and strong(m)(r)
    G1 = {m: interval(per_draw(m, lambda r: r["strength"] < .04, base="used"), len(TRAINED)) for m in TRAINED}
    G2 = {m: interval(per_draw(m, both(m), base="used"), 3) for m in ("linear", "rf", "xgb")}
    more = {m: interval(per_draw(m, both(m)) - per_draw(m, v2)) for m in TRAINED}
    out = {"half_years": len(R), "draws": draws, "G1 below 0.04": G1, "G2 at or above": G2, "with strength minus v2": more}
    out["holds"] = {"G1": all(v[1] <= 0 for v in G1.values()), "G2": all(v[1] > 0 for v in G2.values()), "G3": more["rf"][1] > 0, "G4": all(more[m][1] > 0 for m in ("tide", "nbeats"))}
    ways = {"always": lambda m: lambda r: True, "v2": lambda m: v2, "strength only": strong, "v2 and strength": both}
    out["policies"] = {w: {m: interval(per_draw(m, f(m))) for m in TRAINED} for w, f in ways.items()}
    edges = [0, .02, .04, .06, .08, .1, .14, .2, 9]
    out["bands"] = {f"{lo}-{hi}": {"half_years": sum(lo <= r["strength"] < hi for r in R)} | {m: interval(v) for m in TRAINED if len(v := per_draw(m, lambda r: lo <= r["strength"] < hi, base="used")) > 2} for lo, hi in zip(edges, edges[1:])}
    out["counts"] = {"advised": sum(map(v2, R)), "advised, below 0.04": sum(v2(r) and r["strength"] < .04 for r in R), "0.04 or above, not advised": sum(not v2(r) and r["strength"] >= .04 for r in R)}
    out[APART] = {m: interval(per_draw(m, lambda r: True, A)) for m in TRAINED} if A else None
    return out


if __name__ == "__main__":
    if sys.argv[1:2] == ["rules"]:
        P = [p for p in sorted((E.ROOT / "runs").glob("EXP-041-R*/rows.json")) if "COMPLETED" in (p.parent / "run_metadata.json").read_text(encoding="utf-8")]
        R = [r for p in P for r in json.loads(p.read_text(encoding="utf-8"))]
        assert len(R) == 10 * len(CASES) * 6 and len({(r["case"], r["draw"], r["half"]) for r in R}) == len(R), len(R)
        out = {"label": "SYNTHETIC, exploratory; limits fixed on draws 1-10, judged on draws 71-80"} | judge(R)
        (E.ROOT / "results/rambu_strength.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
        print(json.dumps(out))
        sys.exit()
    cfg, out, t0 = json.loads(Path(os.environ["RW_CONFIG"]).read_text(encoding="utf-8")), Path(os.environ["RW_RUN_DIR"]), time.time()
    S = json.loads(SETTINGS.read_text(encoding="utf-8"))["settings"]
    jobs, rows = [(c, k, h, cfg["models"], S) for k in cfg["draws"] for c in CASES for h in range(6)], []
    with ProcessPoolExecutor(cfg["workers"]) as ex:
        for r in ex.map(work, jobs):
            rows.append(r)
            if len(rows) % 42 == 0:
                print(len(rows), "of", len(jobs), f"{time.time() - t0:.0f} s", flush=True)
    (out / "rows.json").write_text(json.dumps(rows), encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps({"metrics": {"rows": len(rows), "seconds": time.time() - t0}}), encoding="utf-8")

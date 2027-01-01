"""EXP-043 (SYNTHETIC): FEDE (official code, run in Colab) against RAMBU v2 of EXP-039. Plan: 05_methodology/rambu_covariate_plan.md, section 27, rule B6.
Usage: rambu_fede.py import <zip> <run folder>; rambu_fede.py rules"""
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

import engine as E
import rambu_ablation as A

PLANNED = {"F1": ("return", 0), "F2": ("return", 1), "F3": ("direction", 0), "F4 return": ("return", 2), "F4 direction": ("direction", 2)}
POSTHOC = {"day one return": ("return", 3), "day one direction": ("direction", 3), "F3 reversed": ("direction", 0)}
SOURCES = ("sent", "lvol", "pair")


def take(zip_, out):
    z = zipfile.ZipFile(zip_)
    R, info = [json.loads(q) for q in z.read("fede_rows.jsonl").decode().splitlines()], json.loads(z.read("info.json"))
    keys = {(r["part"], r["case"], r["draw"], r["half"]) for r in R}
    want = {("calibrate", "none", k, h) for k in range(1001, 1201) for h in range(6)} | {("evaluate", c, k, h) for c in A.EVERY for k in range(41, 71) for h in range(6)}
    assert keys == want and len(R) == len(keys)
    assert all(np.isfinite(r[t][s]).all() and len(r[t][s]) == 4 for r in R for t in ("return", "direction") for s in SOURCES)
    (out / "rows.json").write_text(json.dumps(R), encoding="utf-8")
    (out / "colab_info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps({"metrics": {"rows": len(R)}}), encoding="utf-8")


def values(rows, way):
    t, i = (PLANNED | POSTHOC)[way]
    return (-1 if way == "F3 reversed" else 1) * np.array([[r[t][s][i] for s in SOURCES] for r in rows])


def limits(null, share=.05):
    """One limit per comparison at a common tail share, the largest with something advised in at most `share`."""
    n, best = len(null), None
    order = np.sort(null, 0)[::-1]
    for k in range(1, n):
        if (null > order[k]).any(1).mean() > share:
            break
        best = order[k]
    return best


def advise(v, lim):
    s = [k for k, x, q in zip(SOURCES[:2], v, lim) if x > q]
    return sorted(s or (SOURCES[:2] if v[2] > lim[2] else []))


if __name__ == "__main__":
    if sys.argv[1] == "import":
        take(sys.argv[2], Path(sys.argv[3]))
        sys.exit()
    F, R = A.read("EXP-043"), A.read("EXP-039")
    cal, ev = list(F["calibrate"].values()), F["evaluate"]
    draws = sorted({k[1] for k in ev})
    T, table = A.report(R["evaluate"], {"v2": A.calibrated(list(R["calibrate"].values()), "v2")}, draws)
    out = {"label": "SYNTHETIC, exploratory; Colab", "draws": len(draws), "v2": table["v2"]}
    for w in PLANNED | POSTHOC:
        lim = limits(values(cal, w))
        T[w] = {c: np.array([np.mean([advise(v, lim) == A.answer(c, h) for h, v in enumerate(values([ev[c, k, h] for h in range(6)], w))]) for k in draws]) for c in A.SCORED}
        mean = lambda c: round(100 * float(A.over(T, w, c).mean()), 1)
        sent = lambda c: round(100 * float(np.mean([bool(advise(v, lim)) for v in values([ev[c, k, h] for k in draws for h in range(6)], w)])), 1)
        out[w] = {"post hoc": w in POSTHOC, "limits": [round(float(x), 4) for x in lim], "advised without a hint, calibration": round(100 * float(np.mean([bool(advise(v, lim)) for v in values(cal, w)])), 1), "all": mean(A.SCORED)} | {g: mean(c) for g, c in A.GROUPS.items()} | {"per case": {c: mean([c]) for c in A.SCORED}, "v2 minus, all": A.gap(A.over(T, "v2", A.SCORED), A.over(T, w, A.SCORED), 3), "v2 minus, groups": {g: A.gap(A.over(T, "v2", c), A.over(T, w, c), 3) for g, c in A.GROUPS.items()}}
    out["B6"] = {w: out[w]["v2 minus, all"] for w in ("F1", "F2", "F3")} | {"holds": all(out[w]["v2 minus, all"][1] > 0 for w in ("F1", "F2", "F3"))}
    (E.ROOT / "results/rambu_fede.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out["B6"]))
    for w in ("v2", *PLANNED, *POSTHOC):
        print(w, {k: v for k, v in out[w].items() if k not in ("per case", "v2 minus, groups", "limits", "limit")})
    print({w: {c: out[w]["per case"][c] for c in ("sentiment 60", "sentiment 70", "sentiment 80", "volatility 70", "volatility 80", "both 70", "both 80", "already in the price", "vanished")} for w in ("v2", "F1", "F4 return", "day one direction")})

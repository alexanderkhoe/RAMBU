"""EXP-034 (SYNTHETIC): when to leave the default model, and rules M1 to M5 of 05_methodology/rambu_covariate_plan.md, section 16. Written before any result was read.
Usage: analyse_rambu_choice.py table [tirex] | rules"""
import json
import sys

import numpy as np
from scipy import stats

import engine as E
from rambu_choice import TRAINED
from rambu_full import CASES

PATTERNS, OTHERS = ("own", "level", "middle", "product"), (*TRAINED[1:], "tirex")
TABLE = E.ROOT / "configs/rambu_choice_table.json"


def rows(part):
    """Rows of one part; the errors of TiRex-2, run apart, are added to the row of the same case, draw and half-year."""
    R = {}
    for p in sorted((E.ROOT / "runs").glob("EXP-034-R*/rows.json")):
        m = json.loads((p.parent / "run_metadata.json").read_text(encoding="utf-8"))
        if json.dumps(m).count("COMPLETED") == 0:
            continue
        for r in json.loads(p.read_text(encoding="utf-8")):
            if "setting" not in r and r["part"] == part:
                q = R.setdefault((r["case"], r["draw"], r["half"]), r)
                assert q["pattern"] == r["pattern"] and q["walk"] == r["walk"]
                q["error"] |= r["error"]
                q["right"] |= r["right"]
    return list(R.values())


def interval(v, alpha=.05):
    v = np.asarray(v, float)
    h = stats.t.ppf(1 - alpha / 2, len(v) - 1) * v.std(ddof=1) / len(v) ** .5
    return [float(v.mean()), float(v.mean() - h), float(v.mean() + h)]


def learn():
    R, out = rows("learn"), {}
    for p in PATTERNS:
        q = [r for r in R if r["pattern"] == p]
        D = sorted({r["draw"] for r in q})
        err = lambda m, k: 100 * sum(r["error"][m] for r in q if r["draw"] == k) / sum(r["walk"] for r in q if r["draw"] == k)
        out[p] = {"half_years": len(q), "draws": len(D), "gain": {}, "default_minus_other": {}}
        for m in ("rf", *OTHERS):
            if q and all(m in r["error"] for r in q):
                out[p]["gain"][m] = float(np.mean([100 - err(m, k) for k in D]))
                if m != "rf" and len(D) > 2:
                    out[p]["default_minus_other"][m] = interval([err("rf", k) - err(m, k) for k in D], .05 / 28)  # positive: the other is better
    return out


def advice(L, allowed):
    t = {}
    for p, v in L.items():
        ok = [m for m, d in v["default_minus_other"].items() if m in allowed and d[1] > 0]
        t[p] = max(ok, key=lambda m: v["default_minus_other"][m][0]) if ok else "rf"
    return t


def rules(R, table, models):
    """Errors in % of the random walk's, per case and draw."""
    D, C = sorted({r["draw"] for r in R}), list(CASES)
    A = {k: np.zeros((len(C), len(D))) for k in (*models, "walk", "RAMBU", "RAMBU, default only", "rf, all covariates", *[f"steps 1-2 + {m}" for m in models])}
    H = {k: np.zeros((len(C), len(D))) for k in A if k != "walk"}
    N, W = np.zeros((len(C), len(D))), np.zeros((len(C), len(D)))
    for r in R:
        i, w, e, h = (C.index(r["case"]), D.index(r["draw"])), r["pattern"], r["error"], r["right"]
        N[i] += r["days"]
        W[i] += r["walk"]
        pick = {m: m for m in models} | {"RAMBU": table[w] if w else None, "RAMBU, default only": "rf" if w else None, "rf, all covariates": "rf__all"} | {f"steps 1-2 + {m}": m if w else None for m in models}
        for k, m in pick.items():
            A[k][i] += e[m] if m else r["walk"]
            H[k][i] += h[m] if m else r["days"] / 2
        A["walk"][i] += r["walk"]
    A, H = {k: 100 * v / W for k, v in A.items()}, {k: 100 * v / N for k, v in H.items()}
    single = [*models, "walk"]
    best = np.min([A[m].mean(1) for m in single], 0)
    fit = {k: A[k].mean(1) <= best + .5 for k in (*single, "RAMBU", "RAMBU, default only")}
    minus = lambda a, b: interval((A[a] - A[b]).mean(0))  # positive: b has the lower error
    # M5: share of cases that are suitable, RAMBU against the mean of all single choices, jackknife over draws
    def lead(keep):
        q = {k: A[k][:, keep].mean(1) for k in (*single, "RAMBU")}
        b = np.min([q[m] for m in single], 0) + .5
        return float((q["RAMBU"] <= b).mean() - np.mean([(q[m] <= b).mean() for m in single]))
    n = len(D)
    full, jack = lead(list(range(n))), np.array([lead([j for j in range(n) if j != i]) for i in range(n)])
    se = ((n - 1) / n * ((jack - jack.mean()) ** 2).sum()) ** .5
    m5 = [full, float(full - stats.t.ppf(.975, n - 1) * se), float(full + stats.t.ppf(.975, n - 1) * se)]
    m2, m3 = minus("rf, all covariates", "RAMBU"), minus("RAMBU, default only", "RAMBU")
    other = {m: interval((A["steps 1-2 + rf"] - A[f"steps 1-2 + {m}"]).mean(0), .05 / (len(models) - 1)) for m in models if m != "rf"}
    return {"draws": n, "table": table, "M1": {"holds": bool(fit["RAMBU"].mean() >= .8), "share": float(fit["RAMBU"].mean())}, "M2": {"holds": m2[1] > 0, "difference": m2}, "M3": {"holds": m3[1] > 0, "difference": m3},
            "M4": {"holds": not any(v[1] > 0 for v in other.values()), "default_minus_other": other}, "M5": {"holds": m5[1] > 0, "lead": m5},
            "suitable_share": {k: float(v.mean()) for k, v in fit.items()}, "suitable": {c: [k for k in single if fit[k][i]] for i, c in enumerate(C)}, "RAMBU_suitable": {c: bool(fit["RAMBU"][i]) for i, c in enumerate(C)},
            "gain_by_case": {c: {k: float(100 - v[i].mean()) for k, v in A.items() if not k.startswith("steps")} for i, c in enumerate(C)}, "mean_gain": {k: float(100 - v.mean()) for k, v in A.items()}, "right_pct_by_case": {c: {k: float(v[i].mean()) for k, v in H.items() if not k.startswith("steps")} for i, c in enumerate(C)}}


if __name__ == "__main__":
    if sys.argv[1] == "table":
        L, key = learn(), "with_tirex" if sys.argv[2:] == ["tirex"] else "trained"
        T = json.loads(TABLE.read_text(encoding="utf-8")) if TABLE.exists() else {}
        assert key not in T, "this table is already frozen"
        T[key] = {"table": advice(L, OTHERS if key == "with_tirex" else TRAINED), "learned": L}
        TABLE.write_text(json.dumps(T, indent=1), encoding="utf-8")
        print(json.dumps(T[key], indent=1))
        sys.exit()
    R, T = rows("judge"), json.loads(TABLE.read_text(encoding="utf-8"))
    out = {"label": "SYNTHETIC, exploratory", "main": rules(R, T["trained"]["table"], TRAINED)}
    q = [r for r in R if "tirex" in r["error"]]
    if q and "with_tirex" in T:
        out["with_tirex"] = rules(q, T["with_tirex"]["table"], (*TRAINED, "tirex"))
    (E.ROOT / "results/rambu_choice.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))

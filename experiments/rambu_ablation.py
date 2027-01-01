"""EXP-039 and EXP-040 (SYNTHETIC): RAMBU v1, v2, ablations A1 to A7 and MAPS on one price and two covariates. Plan: 05_methodology/rambu_covariate_plan.md, sections 26 to 26d.
Parts: calibrate (nothing useful), evaluate, strength (draws of EXP-037). Outside a run: rambu_ablation.py rules"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import engine as E
import rambu_v2 as V
from rambu_rivals import MAIN
from rambu_two import REASON, WANT, stored
from two_covariates import CASES, EXTRA, make

COPIES, GAP = 99, 30
EVERY = CASES | EXTRA


def score(S, y, k):
    """MAPS for one step ahead: agreement of the directions after the k nearest windows."""
    S = S.astype(np.float32)
    q = (S ** 2).sum(1)
    D = q[:, None] + q - 2 * (S @ S.T)
    np.fill_diagonal(D, np.inf)
    N = np.argpartition(D, k, axis=1)[:, :k]
    return float(abs((y[:, None] * y[N]).mean(1)).mean())


def windows(c, days):
    n = len(c) - days
    W = np.column_stack([c[i:i + n] for i in range(days)])
    return (W - W.mean(0)) / (W.std(0) + 1e-8)


def maps(ret, cov, seed, version, copies=COPIES):
    """Score of the task, and per covariate p and standardised value against time-shifted copies. M1: settings of the official code, five past days; M2: ranks, one past day."""
    r, days = np.random.default_rng([3900, seed]), 5 if version == "M1" else 1
    X = {"ret": ret, **cov}
    if version == "M2":
        X = {k: V.rank(v[None])[0] for k, v in X.items()}
    y = np.sign(ret[days:] - ret[days:].mean()) if version == "M1" else np.sign(ret)[days:]
    k, W = int(np.log2(len(y))), {a: windows(c, days) for a, c in X.items()}
    whole, out = score(np.column_stack(list(W.values())), y, k), {}
    for a in cov:
        rest = [W[b] for b in W if b != a]
        null = np.array([score(np.column_stack([*rest, windows(np.roll(X[a], int(s)), days)]), y, k) for s in r.integers(GAP, len(ret) - GAP, copies)]) if copies else np.zeros(0)
        out[a] = [float((1 + (null >= whole).sum()) / (copies + 1)), float((whole - null.mean()) / null.std())] if copies else None
    return {"score": whole, "covariates": out}


def work(job):
    case, draw, half, methods, copies = job
    d = make(case, draw)
    a, b, _ = E.refits(d["days"])[half]
    ret, cov, row = d["ret"][a:b], {k: d[k][a:b] for k in MAIN}, {"case": case, "draw": draw, "half": half}
    if "rambu" in methods:
        usual, chosen = V.v1(ret, cov)
        row["search"] = {"v1": chosen}
        for n, o in V.VARIANTS.items():
            row["search"][n], first = V.search(ret, cov, 1.01, **o)
            if n == "v2":
                row["reason"] = {"v1": {k: q["reason"] for k, q in usual["report"].items()}, "v2": V.reasons(list(cov), row["search"][n], first, V.facts(ret, cov))}
                row["strength"], row["wald"] = max(first["strength"].values()), max(first["wald"].values())
    for m in [m for m in methods if m != "rambu"]:
        row[m] = maps(ret, cov, draw * 10 + half, m, copies)
    return row


def answer(case, half):
    kind, hit = EVERY[case]
    if kind in ("extreme", "bands"):
        return ["sent"]
    if kind in WANT and hit >= .55:
        return sorted(WANT[kind]) if hit >= .6 else None
    return ["sent"] if kind == "vanished" and half < 2 else []


def advice(row, way, limit):
    if way in ("M1", "M2"):
        return sorted(k for k, (p, z) in row[way]["covariates"].items() if p < limit)
    return V.choose(row["search"][way], limit)[0]


USUAL = {"v1": .05 / 3, "M1": .025, "M2": .025, "A1": .01, "A2": .01}  # others V.LIMIT


def calibrated(rows, way, share=.05):
    """Largest limit with something advised in at most this share of the half-years where nothing helps."""
    lowest = []
    for r in rows:
        if way in ("M1", "M2"):
            lowest.append(min(p for p, _ in r[way]["covariates"].values()))
        else:
            top, first = 0., 1.
            for f in r["search"][way]:
                top = max(top, f["p"])
                if f["ok"] and f["key"]:
                    first = top
                    break
            lowest.append(first)
    v = np.sort(lowest)
    return float(v[int(share * len(v))])  # advice needs p < limit, so ties at the limit are not advised


def read(exp):
    out = {}
    for p in sorted((E.ROOT / "runs").glob(f"{exp}-R*/rows.json")):
        if "COMPLETED" in (p.parent / "run_metadata.json").read_text(encoding="utf-8"):
            for r in json.loads(p.read_text(encoding="utf-8")):
                out.setdefault(r.pop("part"), {}).setdefault((r["case"], r["draw"], r["half"]), {}).update(r)
    return out


SCORED = [c for c in EVERY if answer(c, 0) is not None]
GROUPS = {"none": ["none"], **{f"links of {h}%": [f"{k} {h}" for k in WANT] for h in (60, 65, 70, 80)}, "extreme sentiment": ["extreme 60", "extreme 70"], "unforeseen shape": ["unforeseen 70", "unforeseen 80"],
          "broken": ["follows the price", "size only", "sentiment 52", "vanished", "already in the price"]}
TARGET = {"A1": ["both 60", "both 65", "both 70", "both 80"], "A2": GROUPS["extreme sentiment"], "A3": ["already in the price"], "A4": ["vanished"]}
WEAK = ["sentiment 60", "volatility 60", "both 60", "extreme 60"]


def tables(rows, limits, draws):
    """Per method: share exactly right per case and draw."""
    return {w: {c: np.array([np.mean([advice(rows[c, k, h], w, t) == answer(c, h) for h in range(6)]) for k in draws]) for c in SCORED} for w, t in limits.items()}


def gap(a, b, tests, seed=39):
    d = np.asarray(a) - np.asarray(b)
    m = d[np.random.default_rng(seed).integers(0, len(d), (20000, len(d)))].mean(1)
    return [round(100 * float(x), 2) for x in (d.mean(), *np.quantile(m, [.025 / tests, 1 - .025 / tests]))]


def over(T, w, cases):
    return np.mean([T[w][c] for c in cases], 0)


def report(rows, limits, draws):
    T = tables(rows, limits, draws)
    return T, {w: {"limit": limits[w], "all": round(100 * float(over(T, w, SCORED).mean()), 1), "without unforeseen shape": round(100 * float(over(T, w, [c for c in SCORED if c not in GROUPS["unforeseen shape"]]).mean()), 1)}
               | {g: round(100 * float(over(T, w, c).mean()), 1) for g, c in GROUPS.items()} | {"per case": {c: round(100 * float(T[w][c].mean()), 1) for c in SCORED}}
               | {"advised when nothing helps": round(100 * float(np.mean([bool(advice(r, w, limits[w])) for (c, _, _), r in rows.items() if c == "none"])), 1)} for w in limits}


def rules():
    A = read("EXP-039")
    ways, ev = ["v1", *V.VARIANTS], A["evaluate"]
    draws = sorted({k[1] for k in ev})
    lim = {w: calibrated(list(A["calibrate"].values()), w) for w in ways}
    T, table = report(ev, lim, draws)
    _, usual = report(ev, {w: USUAL.get(w, V.LIMIT) for w in ways}, draws)
    out = {"label": "SYNTHETIC, exploratory", "draws": len(draws), "calibrated": table, "usual limits": usual}
    out["B1"] = {}
    for w, c in TARGET.items():
        g = gap(over(T, "v2", c), over(T, w, c), 9)
        out["B1"][w] = {"cases": c, "v2 minus": g, "holds": g[0] >= 10 and g[1] > 0}
    out["v2 minus, all cases"] = {w: gap(over(T, "v2", SCORED), over(T, w, SCORED), 9) for w in ways if w != "v2"}
    weak, whole = gap(over(T, "v2", WEAK), over(T, "v1", WEAK), 9), out["v2 minus, all cases"]["v1"]
    out["B2"] = {"weak links": weak, "all cases": whole, "holds": weak[1] > 0 and whole[1] > -2}
    out["reasons"] = {w: {c: round(100 * float(np.mean([r["reason"][w]["sent"] == s for (q, _, h), r in ev.items() if q == c and (c != "vanished" or h in (2, 3))])), 1) for c, s in REASON.items()} for w in ("v1", "v2")}
    out["B3"] = strengths(A["strength"], ("strength", "wald"))
    (E.ROOT / "results/rambu_ablation.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


def strengths(rows, names):
    """Spearman correlation of each measure with the mean gain of the seven trained models, per case and draw of EXP-037; intervals over draws."""
    from scipy.stats import spearmanr
    F = [r for r in stored("forecast") if "rf" in r["error"]]
    keys = sorted({(r["case"], r["draw"]) for r in F})
    draws, r = sorted({k for _, k in keys}), np.random.default_rng(40)
    value = {"gain": {}} | {n: {} for n in names}
    for c, k in keys:
        q = [f for f in F if (f["case"], f["draw"]) == (c, k)]
        models = [m for m in q[0]["error"] if m != "tirex"]
        walk = sum(f["walk"] for f in q)
        value["gain"][c, k] = np.mean([1 - sum(f["error"][m] for f in q) / walk for m in models])
        for n in names:
            value[n][c, k] = np.mean([rows[c, k, h][n] if n in ("strength", "wald") else rows[c, k, h][n]["score"] for h in range(6)])
    M = {n: np.array([[v[c, k] for c in dict.fromkeys(q[0] for q in keys)] for k in draws]) for n, v in value.items()}
    rho = lambda n, i: float(spearmanr(M[n][i].ravel(), M["gain"][i].ravel())[0])
    B = [r.integers(0, len(draws), len(draws)) for _ in range(2000)]
    boot, all_ = {n: np.array([rho(n, i) for i in B]) for n in names}, np.arange(len(draws))
    q = lambda v: [round(float(x), 3) for x in np.quantile(v, [.025, .975])]
    return {"pairs": len(keys), "correlation": {n: [round(rho(n, all_), 3), *q(boot[n])] for n in names}, "strength minus": {n: [round(rho("strength", all_) - rho(n, all_), 3), *q(boot["strength"] - boot[n])] for n in names if n != "strength"}}


if __name__ == "__main__":
    if sys.argv[1:2] == ["rules"]:
        rules()
        sys.exit()
    cfg, out, t0 = json.loads(Path(os.environ["RW_CONFIG"]).read_text(encoding="utf-8")), Path(os.environ["RW_RUN_DIR"]), time.time()
    jobs = [(q["part"], (c, k, h, cfg["methods"], q.get("copies", COPIES))) for q in cfg["parts"] for k in range(*q["draws"]) for c in (q.get("cases") or (CASES if q["part"] == "strength" else EVERY)) for h in range(6)]
    rows = []
    with ProcessPoolExecutor(cfg["workers"]) as ex:
        for (part, _), r in zip(jobs, ex.map(work, [j for _, j in jobs], chunksize=4)):
            rows.append({"part": part} | r)
            if len(rows) % 300 == 0:
                print(len(rows), "of", len(jobs), f"{time.time() - t0:.0f} s", flush=True)
    (out / "rows.json").write_text(json.dumps(rows), encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps({"metrics": {"rows": len(rows), "seconds": time.time() - t0}}), encoding="utf-8")

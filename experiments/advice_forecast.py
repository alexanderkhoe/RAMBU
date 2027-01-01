"""EXP-055: does the advice of the final RAMBU (v5) pay, compared with trying a model first? Plan: 05_methodology/rambu_covariate_plan.md, section 40, rules F1 to F4.
Real Bitcoin days; in the judged part the directions are SYNTHETIC (planted in real sentiment and volatility). Parts: planted, bitcoin, time. Outside a run: advice_forecast.py rules"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import t as student

import engine as E
import rambu_v5 as R5

MAIN, TRIAL = ("sent", "lvol"), 184
SETS = {"price": [], "sent": ["sent"], "lvol": ["lvol"], "both": ["sent", "lvol"]}
HITS = (53, 55, 57, 60, 65)
CASES = {"BP01": ("none", 50)} | {f"BP{2 + 5 * i + j:02d}": (k, h) for i, k in enumerate(("sent", "lvol", "both")) for j, h in enumerate(HITS)} | {"BP17": ("vanished", 65)}
FROM = {"linear": .01, "rf": .02}  # limits of strength of the final version


def real():
    d = E.load_data(E.TEST_END)
    return {"days": d["days"]} | {k: np.asarray(d[k], float) for k in ("ret", *MAIN)}


def plant(d, case, half, rep, family=6300):
    """Bitcoin with made directions: the covariate(s) of the day before, above or below the training median, tell the direction on the set share of the days."""
    kind, hit = CASES[case]
    a, b, e = E.refits(d["days"])[half]
    r, n = np.random.default_rng([family, list(CASES).index(case), rep, half]), e - a
    side = {k: np.where(d[k][a:e] > np.median(d[k][a:b]), 1., -1.) for k in MAIN}
    told = {"none": None, "both": side["sent"] * side["lvol"], "vanished": side["sent"]}.get(kind, side.get(kind))
    way, luck = r.choice([-1., 1.], n), r.random(n)
    if told is not None:
        share = np.full(n, hit / 100)
        if kind == "vanished":
            share[(b - a) // 2:] = .5
        way[1:] = np.where(luck[1:] < share[1:], told[:-1], -told[:-1])
    out = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in d.items()}
    out["ret"][a:e] = way * abs(d["ret"][a:e])
    return out


def truth(case):
    kind, _ = CASES[case]
    return {"none": None, "vanished": None}.get(kind, kind)


def name(cov):
    return "both" if len(cov) == 2 else cov[0] if cov else None


def trial(d, half, S, seed):
    """Forests on all but the last 184 training days against the random walk on those days. Returns error per set, error of the walk and one-sided p of a paired t test."""
    from rambu_choice import predict
    a, b, _ = E.refits(d["days"])[half]
    y = d["ret"][b - TRIAL:b]
    out, walk = {}, abs(y)
    for k, keep in SETS.items():
        x = walk - abs(y - predict(d, "rf", S["rf"], keep, seed, a, b - TRIAL, b))
        out[k] = [float((walk - x).sum()), float(student.sf(x.mean() / (x.std(ddof=1) / TRIAL ** .5), TRIAL - 1))]
    return out, float(walk.sum())


def work(job):
    import torch
    torch.set_num_threads(1)
    from rambu_choice import predict
    d, case, half, rep, S, family = job
    a, b, e = E.refits(d["days"])[half]
    if case != "BTC":
        d = plant(d, case, half, rep, family)
    y = d["ret"][b:e]
    tried, walk = trial(d, half, S, rep)
    x = R5.assess(d["ret"][a:b], {k: d[k][a:b] for k in MAIN})
    err = lambda p: [float(abs(y - p).sum()), float(abs(np.exp(p - y) - 1).sum())]  # return; price, as a share of the price
    fits = {("rf", k): predict(d, "rf", S["rf"], keep, rep, a, b, e) for k, keep in SETS.items()}
    if x["advised"] and FROM["linear"] < x["strength"] <= FROM["rf"]:
        fits["linear", name(x["advised"])] = predict(d, "linear", S["linear"], x["advised"], rep, a, b, e)
    return {"case": case, "half": half, "rep": rep, "days": len(y), "walk": err(np.zeros(len(y))), "error": {f"{m} {k}": err(p) for (m, k), p in fits.items()}, "daily": {f"{m} {k}": (abs(y) - abs(y - p)).tolist() for (m, k), p in fits.items()} if case == "BTC" else None,
            "trial": tried, "trial walk": walk, "advised": name(x["advised"]), "strength": x["strength"]}


def decide(r):
    """What every way uses in the coming half-year: a key of r['error'], or None for the random walk."""
    best = min(r["trial"], key=lambda k: r["trial"][k][0])
    wins, sure = r["trial"][best][0] < r["trial walk"], r["trial"][best][1] < .05 / len(SETS)
    a, s = r["advised"], r["strength"]
    right = truth(r["case"]) if r["case"] != "BTC" else None
    return {"always": "rf both", "usual trial": f"rf {best}" if wins else None, "strict trial": f"rf {best}" if wins and sure else None,
            "RAMBU": None if not a or s <= FROM["linear"] else f"rf {a}" if s > FROM["rf"] else f"linear {a}", "RAMBU, no limits": f"rf {a}" if a else None, "right answer": f"rf {right}" if right else None}


def gains(R, way, measure=0):
    """Gain over the random walk in % per repeat, all given half-years together."""
    out = []
    for k in sorted({r["rep"] for r in R}):
        q = [(r, decide(r)[way] if way != "price only" else "rf price") for r in R if r["rep"] == k]
        walk = sum(r["walk"][measure] for r, _ in q)
        out.append(100 * (1 - sum(r["error"][u][measure] if u else r["walk"][measure] for r, u in q) / walk))
    return np.array(out)


def interval(v, tests=1):
    h = student.ppf(1 - .025 / tests, len(v) - 1) * v.std(ddof=1) / len(v) ** .5
    return [round(float(x), 3) for x in (v.mean(), v.mean() - h, v.mean() + h)]


WAYS = ["always", "usual trial", "strict trial", "RAMBU", "RAMBU, no limits", "right answer"]


def judge(R):
    by = {c: [r for r in R if r["case"] == c] for c in CASES}
    G = {w: {c: gains(by[c], w) for c in CASES} for w in (*WAYS, "price only")}
    at = lambda w, h: G[w]["BP01"] if h == 50 else np.mean([G[w][c] for c, (k, x) in CASES.items() if x == h and k in ("sent", "lvol", "both")], 0)
    every = lambda w: np.mean([at(w, h) for h in (50, *HITS)], 0)
    F = {"F1": interval(np.mean([at("RAMBU", 60), at("RAMBU", 65)], 0), 4), "F2": interval(G["RAMBU"]["BP01"], 4), "F3": interval(every("RAMBU") - every("usual trial"), 4), "F4": interval(every("RAMBU") - every("strict trial"), 4)}
    word = lambda v: "better" if v[1] > 0 else "not worse" if v[1] > -.1 else "fails"
    use = lambda w, c: round(100 * float(np.mean([decide(r)[w] is not None for r in by[c]])), 1)
    hit = lambda w, c: round(100 * float(np.mean([(decide(r)[w] or "x none").split()[1] == (truth(c) or "none") for r in by[c]])), 1)
    both = lambda f: {w: {c: f(w, c) for c in CASES} for w in WAYS}
    return {"rules": {"F1": F["F1"] + [F["F1"][1] > 0], "F2": F["F2"] + [F["F2"][1] > -.1], "F3": F["F3"] + [word(F["F3"])], "F4": F["F4"] + [word(F["F4"])]},
            "no limits minus limits, all strengths": interval(every("RAMBU, no limits") - every("RAMBU")), "all strengths": {w: interval(every(w)) for w in G},
            "by strength": {w: {h: interval(at(w, h)) for h in (50, *HITS)} | {"vanished": interval(G[w]["BP17"])} for w in G}, "sd over repeats": {w: {h: round(float(at(w, h).std(ddof=1)), 2) for h in (50, *HITS)} | {"vanished": round(float(G[w]["BP17"].std(ddof=1)), 2)} for w in G},
            "RAMBU minus": {w: {h: interval(at("RAMBU", h) - at(w, h)) for h in (50, *HITS)} | {"vanished": interval(G["RAMBU"]["BP17"] - G[w]["BP17"])} for w in ("always", "usual trial", "strict trial")},
            "by case": {w: {c: interval(v) for c, v in q.items()} for w, q in G.items()}, "a model is used, %": both(use), "exactly right, %": both(hit)}


def read(part):
    out = []
    for p in sorted((E.ROOT / "runs").glob("EXP-055-R*/rows.json")):
        m = json.loads((p.parent / "run_metadata.json").read_text(encoding="utf-8"))
        if m["status"] == "COMPLETED":
            out += [r for r in json.loads(p.read_text(encoding="utf-8")) if r["part"] == part]
    return out


def rules():
    from stats import block_interval
    R, B, T = read("planted"), read("bitcoin"), read("time")
    assert len(R) == len({(r["case"], r["rep"], r["half"]) for r in R}) == len(CASES) * 40 * 6, len(R)
    out = {"label": "SYNTHETIC directions on real Bitcoin days; exploratory; 40 repeats, same days and covariates in each", "planted": judge(R)}
    out["planted, without 2023"] = {k: v for k, v in judge([r for r in R if r["half"] not in (2, 3)]).items() if k in ("rules", "by strength")}
    share = lambda m, w: [float(gains([r for r in R if r["case"] == c], w, m).mean()) for c in CASES]
    out["gain by MAPE of the price minus gain by MAE of the return, largest"] = round(max(abs(a - b) for w in WAYS for a, b in zip(share(0, w), share(1, w))), 3)
    days, seeds = sum(r["days"] for r in B if r["rep"] == B[0]["rep"]), sorted({r["rep"] for r in B})
    total = lambda w, m: [100 * sum(r["error"][u][m] if (u := (decide(r)[w] if w != "price only" else "rf price")) else r["walk"][m] for r in B if r["rep"] == s) / days for s in seeds]
    zero = lambda r: np.zeros(r["days"])
    daily = lambda w: np.mean([np.concatenate([np.array(r["daily"][u]) if (u := decide(r)[w]) else zero(r) for r in sorted(B, key=lambda q: q["half"]) if r["rep"] == s]) for s in seeds], 0)
    out["bitcoin"] = {"label": "real Bitcoin, described only; years used before", "walk, MAE and MAPE": [round(100 * sum(r["walk"][m] for r in B if r["rep"] == seeds[0]) / days, 3) for m in (0, 1)],
                      "MAE and MAPE, mean over seeds, and sd of MAE": {w: [round(float(np.mean(total(w, 0))), 3), round(float(np.mean(total(w, 1))), 3), round(float(np.std(total(w, 0), ddof=1)), 4)] for w in ("price only", *WAYS[:-1])},
                      "gain over the walk in points of return, 95%": {w: [round(100 * float(x), 4) for x in block_interval(lambda i, v=daily(w): v[i].mean(), days)] + [round(100 * float(daily(w).mean()), 4)] for w in WAYS[:-1]},
                      "used per half-year": {w: [[decide(r)[w] for r in B if r["half"] == h] for h in range(6)] for w in WAYS[1:-1]}}
    out["time, ms, median and quartiles"] = {k: np.percentile([r[k] for r in T], [50, 25, 75]).round(1).tolist() for k in ("trial", "RAMBU")}
    (E.ROOT / "results/advice_forecast.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    p = out["planted"]
    print(json.dumps(p["rules"]), "\nno limits minus limits", p["no limits minus limits, all strengths"])
    for k in ("by strength", "a model is used, %", "exactly right, %"):
        print(k)
        for w, v in p[k].items():
            print("  ", w, v)
    print("RAMBU minus", p["RAMBU minus"], "\nwithout 2023", json.dumps(out["planted, without 2023"]), "\n", json.dumps(out["bitcoin"]), "\n", out["time, ms, median and quartiles"], out["gain by MAPE of the price minus gain by MAE of the return, largest"])


if __name__ == "__main__":
    if sys.argv[1:] == ["rules"]:
        rules()
        sys.exit()
    from rambu_choice import SETTINGS
    cfg, out, t0, rows = json.loads(Path(os.environ["RW_CONFIG"]).read_text(encoding="utf-8")), Path(os.environ["RW_RUN_DIR"]), time.time(), []
    S, d = json.loads(SETTINGS.read_text(encoding="utf-8"))["settings"], real()
    if cfg["part"] == "time":  # one process, nothing else running; order alternates
        trial(d, 0, S, 0), R5.assess(d["ret"][:731], {k: d[k][:731] for k in MAIN})  # warm-up
        for i in range(cfg["repeats"] * 6):
            q = plant(d, list(CASES)[i % len(CASES)], i % 6, i // 6, 6398)
            a, b, _ = E.refits(d["days"])[i % 6]
            ways = {"trial": lambda: trial(q, i % 6, S, i), "RAMBU": lambda: R5.assess(q["ret"][a:b], {k: q[k][a:b] for k in MAIN})}
            row = {"part": "time"}
            for k in sorted(ways, reverse=i % 2 == 0):
                t = time.perf_counter()
                ways[k]()
                row[k] = 1000 * (time.perf_counter() - t)
            rows.append(row)
    else:
        jobs = [(d, c, h, k, S, cfg.get("family", 6300)) for k in range(*cfg["repeats"]) for c in (CASES if cfg["part"] == "planted" else ["BTC"]) for h in range(6)]
        with ProcessPoolExecutor(cfg["workers"]) as ex:
            for r in ex.map(work, jobs, chunksize=6):
                rows.append({"part": cfg["part"]} | r)
                if len(rows) % 102 == 0:
                    print(len(rows), "of", len(jobs), f"{time.time() - t0:.0f} s", flush=True)
    (out / "rows.json").write_text(json.dumps(rows), encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps({"metrics": {"rows": len(rows), "seconds": time.time() - t0}}), encoding="utf-8")

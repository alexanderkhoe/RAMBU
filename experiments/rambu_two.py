"""EXP-037 (SYNTHETIC): main test with one price and two covariates. Plan: 05_methodology/rambu_covariate_plan.md, section 20. Parts: advice, forecast. Outside a run: rambu_two.py rules"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import engine as E
from rambu3 import assess
from rambu_choice import SETTINGS, TRAINED, predict
from rambu_full import pattern, with_features
from two_covariates import CASES, HITS, make

MAIN = ("sent", "lvol")
WANT = {"sentiment": {"sent": "level"}, "volatility": {"lvol": "level"}, "both": {"sent": "product with lvol", "lvol": "product with sent"}}
REASON = {"follows the price": "follows the price", "size only": "size, not direction", "vanished": "vanished", "already in the price": "already in the price"}


def judge(d, half):
    a, b, e = E.refits(d["days"])[half]
    return (a, b, e), assess(d["ret"][a:b], {k: d[k][a:b] for k in MAIN})


def work(job):
    import torch
    torch.set_num_threads(int(os.environ.get("E_THREADS", "1")))
    part, case, draw, half, models, S = job
    d = make(case, draw)
    (a, b, e), q = judge(d, half)
    way, y = pattern(q), d["ret"][b:e]
    row = {"part": part, "case": case, "draw": draw, "half": half, "pattern": way, "advised": q["advised"], "levels": q["levels"], "reasons": {k: v["reason"] for k, v in q["report"].items()}, "days": len(y), "walk": float(abs(y).sum()), "error": {}, "right": {}}
    if part == "forecast":
        f, keep = with_features(d, q["kept"], a, b) if way else (d, list(MAIN))
        for m in models:
            p = predict(f, m, S[m], keep, draw, a, b, e)
            row["error"][m], row["right"][m] = float(abs(y - p).sum()), int((np.sign(p) == np.sign(y)).sum())
    return row


def stored(part):
    R = {}
    for p in sorted((E.ROOT / "runs").glob("EXP-037-R*/rows.json")):
        if "COMPLETED" in (p.parent / "run_metadata.json").read_text(encoding="utf-8"):
            for r in json.loads(p.read_text(encoding="utf-8")):
                if r["part"] == part:
                    q = R.setdefault((r["case"], r["draw"], r["half"]), r)
                    assert q["walk"] == r["walk"] and q["pattern"] == r["pattern"]
                    q["error"] |= r["error"]
                    q["right"] |= r["right"]
    return list(R.values())


def advice(R):
    mean = lambda v: float(np.mean(v)) if len(v) else None
    of = lambda c, h=range(6): [r for r in R if r["case"] == c and r["half"] in h]
    out = {"cases": {}}
    for c, (kind, hit) in CASES.items():
        q = of(c)
        out["cases"][c] = {"sentiment_advised": mean(["sent" in r["advised"] for r in q]), "volatility_advised": mean(["lvol" in r["advised"] for r in q]), "random_walk": mean([r["pattern"] is None for r in q]), "by_half_year": [mean([bool(r["advised"]) for r in of(c, (h,))]) for h in range(6)],
                           "reasons": {k: {s: mean([r["reasons"][k] == s for r in q]) for s in sorted({r["reasons"][k] for r in q})} for k in MAIN}}
    k1 = mean([bool(r["advised"]) for r in of("none")])
    found, useless, form = {}, {}, []
    for c, (kind, hit) in CASES.items():
        if kind in WANT and hit >= .55:
            found[c] = mean([k in r["advised"] for r in of(c) for k in WANT[kind]])
            if kind != "both":
                useless[c] = mean([k in r["advised"] for r in of(c) for k in MAIN if k not in WANT[kind]])
            form += [f in r["levels"][k]["features"] for r in of(c) if hit >= .65 for k, f in WANT[kind].items() if k in r["advised"]]
    strong = lambda t: [v for c, v in t.items() if CASES[c][1] >= .65]
    why = {c: mean([r["reasons"]["sent"] == s for r in of(c, (2, 3) if c == "vanished" else range(6))]) for c, s in REASON.items()}
    return out | {"found": found, "useless": useless, "reason": why, "K1": {"holds": k1 <= .1, "any": k1}, "K2": {"holds": bool(np.mean(strong(found)) >= .8 and np.mean(strong(useless)) <= .05), "found": mean(strong(found)), "useless": mean(strong(useless))},
                  "K3": {"holds": bool(np.mean(list(why.values())) >= .7), "mean": mean(list(why.values()))}, "K4": {"holds": bool(np.mean(form) >= .8), "mean": mean(form)}}


def forecasts(R, models):
    from analyse_rambu_choice import interval
    D, G = sorted({r["draw"] for r in R}), {}
    names = [c for c in CASES if any(r["case"] == c for r in R)]
    for c in names:
        G[c] = {}
        for m in (*models, "advice"):  # advice: random forest, or the random walk where RAMBU advises it
            g = []
            for k in D:
                q = [r for r in R if r["case"] == c and r["draw"] == k]
                g.append(100 * (1 - sum(r["error"][m] if m != "advice" else r["error"]["rf"] if r["pattern"] else r["walk"] for r in q) / sum(r["walk"] for r in q)))
            G[c][m] = interval(g)
    first = {k: {m: next((int(100 * h) for h in HITS if f"{k} {int(100 * h)}" in G and all(G[f"{k} {int(100 * x)}"][m][1] > 0 for x in HITS if x >= h and f"{k} {int(100 * x)}" in G)), None) for m in models} for k in WANT}
    helps = [c for c in names if CASES[c][0] in WANT and CASES[c][1] >= .55]
    top = {c: max(0., *(G[c][m][0] for m in models)) for c in names}
    ok = {m: float(np.mean([G[c][m][0] >= top[c] - .5 for c in helps])) for m in models}
    return {"draws": len(D), "gain": G, "lowest_strength": first, "suitable_share": ok, "best": {c: max(models, key=lambda m: G[c][m][0]) if top[c] > 0 else "random walk" for c in names}, "K5": {"holds": ok["rf"] >= .8, "share": ok["rf"]}}


if __name__ == "__main__":
    if sys.argv[1:2] == ["rules"]:
        out = {"label": "SYNTHETIC, exploratory", "advice": advice(stored("advice"))}
        F = [r for r in stored("forecast") if "rf" in r["error"]]
        if F:
            out["forecast"] = forecasts(F, TRAINED)
            Q = [r for r in F if "tirex" in r["error"]]
            if Q:
                out["forecast_with_tirex"] = forecasts(Q, (*TRAINED, "tirex"))
        (E.ROOT / "results/rambu_two.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
        sys.exit()
    cfg, out, t0 = json.loads(Path(os.environ["RW_CONFIG"]).read_text(encoding="utf-8")), Path(os.environ["RW_RUN_DIR"]), time.time()
    S = json.loads(SETTINGS.read_text(encoding="utf-8"))["settings"]
    jobs = [(cfg["part"], c, k, h, cfg.get("models", []), S) for k in cfg["draws"] for c in cfg.get("cases") or CASES for h in range(6)]
    rows = []
    with ProcessPoolExecutor(cfg["workers"]) as ex:
        for r in ex.map(work, jobs):
            rows.append(r)
            if len(rows) % 42 == 0:
                print(len(rows), "of", len(jobs), f"{time.time() - t0:.0f} s", flush=True)
    (out / "rows.json").write_text(json.dumps(rows), encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps({"metrics": {"rows": len(rows), "seconds": time.time() - t0}}), encoding="utf-8")

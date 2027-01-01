"""EXP-045: RAMBU v4 and its earlier versions on Bitcoin, daily sentiment and 30-day volatility; planted directions are SYNTHETIC. Plan: 05_methodology/rambu_covariate_plan.md, section 32. Described only."""
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import engine as E
import rambu_ablation as A
import rambu_v2 as V
import rambu_v3 as W
import rambu_v4 as Z
from rambu_v4_test import VARIANTS, advice, path
from stats import block_interval

MAIN, SHARES = ("sent", "lvol"), (.5, .525, .55, .575, .6, .65)
STORED = {"EXP-008": range(1, 7), "EXP-009": range(1, 6), "EXP-012": range(2, 7)}


def windows(d):
    n = len(d["ret"])
    return {str(d["days"][b]): (a, b) for a, b, _ in E.refits(d["days"])} | {"after 2024": (n - E.TRAIN_DAYS, n), "2020-2024": (0, n)}


def advise(job):
    ret, cov, i = job
    x, m = Z.assess(ret, cov), A.maps(ret, cov, i, "M2")
    total = sum(s["strength"] for v in x["detail"].values() if v["use"] for s in v["profile"].values() if s["holds"] == "holds")
    three = W.assess(ret, cov)
    return {"v1": V.v1(ret, cov)[0]["advised"], "v2": V.assess(ret, cov)["advised"], "v3": W.Rambu(ret, cov).advise()[0], "v4": x["advised"], "variants": {n: advice(*path(ret, cov, **o), Z.LIMIT) for n, o in VARIANTS.items()},
            "MAPS": sorted(k for k, q in m["covariates"].items() if q[0] <= .025), "MAPS p": {k: q[0] for k, q in m["covariates"].items()}, "total strength": total, "detail": x["detail"], "reasons v3": three["reasons"], "reasons v2": V.assess(ret, cov)["reasons"]}


def planted(job):
    """SYNTHETIC directions told by one real covariate of the day before."""
    ret, cov, w, name, share, reps = job
    n, high, hits, other = len(ret), np.sign(cov[name] - np.median(cov[name])), 0, 0
    for k in range(reps):
        r = np.random.default_rng([4900, w, MAIN.index(name), int(1000 * share), k])
        s = r.choice([-1., 1.], n)
        s[1:] = np.where(r.random(n - 1) < share, 1, -1) * np.where(high[:-1] == 0, 1, high[:-1])
        got = Z.assess(s * abs(ret), cov)["advised"]
        hits, other = hits + (name in got), other + bool(set(got) - {name})
    return {"window": w, "covariate": name, "share": share, "found": 100 * hits / reps, "the other advised": 100 * other / reps}


def gains():
    """Gain of the stored forecasts over the random walk in %, per half-year and over 2022-2024 with block intervals; errors averaged over seeds."""
    P, true = {}, None
    for e, runs in STORED.items():
        for i in runs:
            q = np.load(E.ROOT / f"runs/{e}-R{i:03d}/predictions.npz")
            true = q["true"] if true is None else true
            assert np.array_equal(true, q["true"])
            for k in q:
                if k.split("_")[-1] in E.FEATURES:
                    P.setdefault(k, []).append(abs(true - q[k]))
    return true, {k: abs(true) - np.mean(v, 0) for k, v in P.items()}


if __name__ == "__main__":
    cfg, out, t0 = json.loads(Path(os.environ["RW_CONFIG"]).read_text(encoding="utf-8")), Path(os.environ["RW_RUN_DIR"]), time.time()
    d = E.load_data(E.TEST_END)
    win = windows(d)
    cut = lambda a, b: (d["ret"][a:b], {k: d[k][a:b] for k in MAIN})
    with ProcessPoolExecutor(cfg["workers"]) as ex:
        adv = dict(zip(win, ex.map(advise, [(*cut(*q), i) for i, q in enumerate(win.values())])))
        plant = list(ex.map(planted, [(*cut(*q), i, k, h, cfg["repeats"]) for i, q in enumerate(win.values()) for k in MAIN for h in SHARES]))
    for p in plant:
        p["window"] = list(win)[p["window"]]
    true, D = gains()
    start = E.refits(d["days"])[0][1]
    assert np.allclose(true, d["ret"][start:])
    half = {str(d["days"][b]): slice(b - start, e - start) for _, b, e in E.refits(d["days"])}
    G = {k: {"all": float(100 * v.sum() / abs(true).sum()), "interval": block_interval(lambda i: 100 * v[i].sum() / abs(true)[i].sum(), len(v), reps=2000), "halves": {h: float(100 * v[s].sum() / abs(true)[s].sum()) for h, s in half.items()}} for k, v in D.items()}
    res = {"label": "Bitcoin, described only; planted directions are SYNTHETIC", "advice": adv, "planted_SYNTHETIC": plant, "stored gains over the random walk, %": G}
    (out / "result.json").write_text(json.dumps(res, default=float), encoding="utf-8")
    (E.ROOT / "results/rambu_v4_bitcoin.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps({"metrics": {f"v4_advised_{w}": len(q["v4"]) for w, q in adv.items()} | {"seconds": time.time() - t0}}), encoding="utf-8")

"""EXP-051: RAMBU v5 on Bitcoin, daily sentiment and 30-day volatility, as v4 in EXP-045; planted directions are SYNTHETIC and the same as there. Plan: 05_methodology/rambu_covariate_plan.md, section 37. Described only."""
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import engine as E
import rambu_v5 as R5
from rambu_bitcoin import MAIN, SHARES, windows


def advise(job):
    x = R5.assess(*job)
    return {"advised": x["advised"], "strength": x["strength"], "report": {" ".join(k): v for k, v in x["report"].items()}}


def planted(job):
    """SYNTHETIC directions told by one real covariate of the day before; same random numbers as rambu_bitcoin.planted."""
    ret, cov, w, name, share, reps = job
    n, high, hits, other = len(ret), np.sign(cov[name] - np.median(cov[name])), 0, 0
    for k in range(reps):
        r = np.random.default_rng([4900, w, MAIN.index(name), int(1000 * share), k])
        s = r.choice([-1., 1.], n)
        s[1:] = np.where(r.random(n - 1) < share, 1, -1) * np.where(high[:-1] == 0, 1, high[:-1])
        got = R5.assess(s * abs(ret), cov)["advised"]
        hits, other = hits + (name in got), other + bool(set(got) - {name})
    return {"window": w, "covariate": name, "share": share, "found": 100 * hits / reps, "the other advised": 100 * other / reps}


if __name__ == "__main__":
    cfg, out, t0 = json.loads(Path(os.environ["RW_CONFIG"]).read_text(encoding="utf-8")), Path(os.environ["RW_RUN_DIR"]), time.time()
    d = E.load_data(E.TEST_END)
    win = windows(d)
    cut = lambda a, b: (d["ret"][a:b], {k: d[k][a:b] for k in MAIN})
    with ProcessPoolExecutor(cfg["workers"]) as ex:
        adv = dict(zip(win, ex.map(advise, [cut(*q) for q in win.values()])))
        plant = list(ex.map(planted, [(*cut(*q), i, k, h, cfg["repeats"]) for i, q in enumerate(win.values()) for k in MAIN for h in SHARES]))
    for p in plant:
        p["window"] = list(win)[p["window"]]
    res = {"label": "Bitcoin, described only; planted directions are SYNTHETIC", "limit of p": R5.ALPHA / 5, "advice": adv, "planted_SYNTHETIC": plant}
    (out / "result.json").write_text(json.dumps(res, default=float), encoding="utf-8")
    (E.ROOT / "results/rambu_v5_bitcoin.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps({"metrics": {f"advised_{w}": len(q["advised"]) for w, q in adv.items()} | {"seconds": time.time() - t0}}), encoding="utf-8")

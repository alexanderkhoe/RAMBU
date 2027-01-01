"""EXP-058 (SYNTHETIC): FEDE in its adapted form (official code of Zenodo 23330544, LightGBM) on draws 391 to 410, and its time. Plan: 05_methodology/rambu_covariate_plan.md, section 45, rule T3.
The calculation is that of notebook 06. Outside a run: fede_new.py check (against the Colab rows of EXP-043); fede_new.py rules"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import engine as E

sys.path.insert(0, str(E.ROOT / "external/fede_v1.0.0/src/FEDE"))
try:  # the code of the author of FEDE is not part of this package, see README.md; `rules` runs without it
    import fede.forecasting.core as core
    from fede.metrics.profiles import profile_descriptors
except ImportError:
    core = None

import rambu_ablation as A  # noqa: E402
import rambu_fede as F  # noqa: E402
import rambu_sota as S  # noqa: E402
import rambu_v5 as R5  # noqa: E402
from rambu_v3_test import ALL, KNOWN, MAIN  # noqa: E402
from rambu_v4_test import answer, limit  # noqa: E402

CFG = json.loads((E.ROOT / "configs/fede_colab_SYNTHETIC.json").read_text(encoding="utf-8"))["fede"]
SEED, DRAWS, WAY = 20261010, range(391, 411), "day one direction"


def history(series, origins, m):
    s = np.asarray(series, float)
    return np.stack([s[o - m + 1:o + 1].ravel() for o in origins])  # the official one, also for two series


if core:
    core.history_matrix = history


def fede(x, cov):
    """As in notebook 06: [change day 1 to 14, early slope, mean gain, gain one day ahead] for each covariate and for both."""
    base, out = core.forecast_errors(x, None, 1, "LightGBM", CFG, SEED)[2], {}
    for name, y in {**cov, "pair": np.column_stack([cov[k] for k in MAIN])}.items():
        aux = core.forecast_errors(x, y, 1, "LightGBM", CFG, SEED + 1000003)[2]
        both = np.concatenate([base.ravel(), aux.ravel()])
        a, b = (profile_descriptors(e, CFG, entropy_range=(both.min(), both.max())) for e in (aux, base))
        gain = np.log((np.sqrt((base ** 2).mean(0)) + 1e-12) / (np.sqrt((aux ** 2).mean(0)) + 1e-12))
        out[name] = [float(q) for q in (a["fede_delta"] - b["fede_delta"], a["fede_early_slope"] - b["fede_early_slope"], gain.mean(), gain[0])]
    return out


def work(job):
    case, draw, half = job
    ret, cov = S.series(case, draw, half)
    return {"case": case, "draw": draw, "half": half, "direction": fede(np.sign(ret), cov)}


def rules():
    R, old, cal = A.read("EXP-058"), A.read("EXP-054"), list(A.read("EXP-043")["calibrate"].values())
    v = R["evaluate"]
    assert set(v) == {(c, k, h) for c in ALL for k in DRAWS for h in range(6)}
    lim, q5 = F.limits(F.values(cal, WAY)), limit(list(old["calibrate"].values()), "v5")
    say = {"RAMBU": lambda k: sorted(q for q in old["evaluate"][k]["advice"]["v5"][q5].split("+") if q), "FEDE": lambda k: F.advise(F.values([v[k]], WAY)[0], lim)}
    T = {w: {q: np.array([np.mean([f((q, k, h)) == sorted(answer(q, h)) for h in range(6)]) for k in DRAWS]) for q in ALL} for w, f in say.items()}
    fresh = [q for q in ALL if q not in A.SCORED]
    kinds = {**{g: q for g, q in A.GROUPS.items() if not g.startswith("broken")}, **{q: [q] for q in A.GROUPS["broken"]}, "new shapes": fresh}
    G = {"22 cases": A.SCORED, "all 30 cases": ALL, **kinds}
    X = {w: {g: A.over(T, w, q) for g, q in G.items()} | {"every kind equal": np.mean([A.over(T, w, q) for q in kinds.values()], 0)} for w in T}
    show = lambda x: [round(100 * float(x.mean()), 1), round(100 * float(x.std(ddof=1)), 1)]
    new = json.loads((E.ROOT / "results/rivals_new.json").read_text(encoding="utf-8"))["table"]["RAMBU"]
    assert all(show(x) == new[g] for g, x in X["RAMBU"].items())  # same series, same counting as EXP-056
    err = lambda f: round(100 * float(np.mean([f(set(say["FEDE"](k)), set(answer(k[0], k[2]))) for k in v])), 1)
    out = {"label": "SYNTHETIC, exploratory; 20 draws; adapted form, limits from EXP-043", "table": {g: show(x) for g, x in X["FEDE"].items()},
           "RAMBU minus, corrected for 5": {g: A.gap(X["RAMBU"][g], X["FEDE"][g], 5) for g in ("22 cases", "every kind equal")}, "RAMBU minus, 95%": {g: A.gap(X["RAMBU"][g], X["FEDE"][g], 1) for g in X["FEDE"]},
           "useless covariate advised": err(lambda s, a: bool(s - a)), "useful covariate missed": err(lambda s, a: bool(a - s)),
           "false advice, no hint": round(100 * float(np.mean([bool(say["FEDE"](k)) for k in v if k[0] == "none"])), 1),
           "ms, median and quartiles": {w: np.percentile([r["ms"][w] for r in R["time"].values()], [50, 25, 75]).round(1).tolist() for w in ("RAMBU", "FEDE")}}
    out["T3"] = all(x[1] > 0 for x in out["RAMBU minus, corrected for 5"].values())
    (E.ROOT / "results/fede_new.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    if sys.argv[1:] == ["check"]:
        R = A.read("EXP-043")["evaluate"]
        jobs, t = [k for k in R if k[1] in (41, 55) and k[2] in (0, 4)][::5], time.time()
        mine = [work(k)["direction"] for k in jobs]
        gap = np.array([[np.abs(np.subtract(m[s], R[k]["direction"][s])) for s in F.SOURCES] for m, k in zip(mine, jobs)])
        print(len(jobs), "series; largest gap per measure", gap.max((0, 1)), f"{(time.time() - t) / len(jobs):.2f} s each")
        sys.exit()
    if sys.argv[1:] == ["rules"]:
        rules()
        sys.exit()
    cfg, out, t0 = json.loads(Path(os.environ["RW_CONFIG"]).read_text(encoding="utf-8")), Path(os.environ["RW_RUN_DIR"]), time.time()
    rows = []
    for i, (c, k) in enumerate((c, k) for k in cfg.get("time", []) for c in KNOWN):
        ret, cov = S.series(c, k, i % 6)
        ways, ms = {"RAMBU": lambda: R5.assess(ret, cov), "FEDE": lambda: fede(np.sign(ret), cov)}, {}
        for w in list(ways)[::1 if i % 2 else -1]:
            t = time.perf_counter()
            ways[w]()
            ms[w] = 1000 * (time.perf_counter() - t)
        if i:  # the first is a warm-up
            rows.append({"part": "time", "case": c, "draw": k, "half": i % 6, "ms": ms})
    jobs = [(c, k, h) for k in range(*cfg["draws"]) for c in ALL for h in range(6)] if cfg.get("draws") else []
    if jobs:
        with ProcessPoolExecutor(cfg["workers"]) as ex:
            for n, r in enumerate(ex.map(work, jobs, chunksize=10), 1):
                rows.append({"part": "evaluate"} | r)
                if n % 300 == 0:
                    print(n, "of", len(jobs), f"{time.time() - t0:.0f} s", flush=True)
    (out / "rows.json").write_text(json.dumps(rows), encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps({"metrics": {"rows": len(rows), "seconds": time.time() - t0}}), encoding="utf-8")

"""EXP-032 (SYNTHETIC): full test of RAMBU's third version. Plan: 05_methodology/rambu_covariate_plan.md, section 12. Usage inside a run; part: judge, teach or forecast."""
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import engine as E
from covariate_library import library
from rambu2 import VAL, forecast
from rambu3 import assess

CASES = {"nothing": ("A", ()), "medium": ("A", ("medium",)), "gradual": ("A", ("gradual",)), "extreme": ("A", ("extreme_only",)), "curved": ("A", ("curved",)), "delayed": ("A", ("delayed",)),
         "flip": ("A", ("flip_signal", "state_flip")), "gated": ("A", ("gated_signal", "state_gate")), "news": ("B", ("news", "momentum")), "slow driver": ("C", ("slow_driver",)), "twin": ("A", ("strong", "twin")),
         "vanished": ("A", ("vanished",)), "fading": ("A", ("fading",)), "reversed": ("A", ("reversed",)), "emerging": ("A", ("emerging",)), "weak": ("A", ("weak",))}
TEACH = {"strong": ("A", ("strong",)), "curved": ("A", ("curved",)), "flip": ("A", ("flip_signal", "state_flip")), "price B": ("B", ())}
ORACLE = {"news": ("news",), "twin": ("strong",), "nothing": (), "weak": ()}


def cases(draw, which):
    """Data and names per case. Four of the six noises come from two other draws."""
    P, X, _ = library(draw)
    X = dict(X)
    useless = ["echo", "size_only", "noise_fast", "noise_slow"]
    for i in (200, 400):
        other = library(draw + i)[1]
        for k in ("noise_fast", "noise_slow"):
            X[f"{k}_{i}"] = other[k]
            useless.append(f"{k}_{i}")
    for c, (price, add) in which.items():
        names = list(add) + useless
        yield c, {"days": P["days"], "ret": P[price]} | {k: X[k] for k in names}, names


def pattern(q):
    k = q["kept"]
    return "product" if any("x" in f for f in k) else "middle" if any("curved" in f for f in k) else "level" if k else "own" if q["own"] else None


def with_features(d, kept, a, b):
    """Data with the kept features as series; places are taken among the training days a..b-1 only."""
    place = lambda k: (np.searchsorted(np.sort(d[k][a:b]), d[k], side="right") - .5) / (b - a) - .5
    out, names = dict(d), []
    for f in kept:
        n = " ".join(f)
        out[n] = place(f[0]) * place(f[2]) if "x" in f else abs(place(f[0])) if "curved" in f else place(f[0])
        names.append(n)
    return out, names


def three(d, q, S, seed, a, b, e):
    """Forecasts of days b..e-1 by the three models RAMBU can advise, trained on a..b-1."""
    f, names = with_features(d, q["kept"], a, b)
    out = {"linear on features": forecast(f, "linear", names, S, seed, a, b, e), "XGBoost on features": forecast(f, "xgb", names, S, seed, a, b, e)}
    return out | {"XGBoost on covariates": forecast(d, "xgb", q["advised"], S, seed, a, b, e) if names else out["XGBoost on features"]}


def judge(draw):
    return [{"draw": draw, "case": c, "half": i} | {k: q[k] for k in ("levels", "own", "chosen", "kept", "advised")} | {"reasons": {k: v["reason"] for k, v in q["report"].items()}}
            for c, d, names in cases(draw, CASES) for i, (a, b, _) in enumerate(E.refits(d["days"])) for q in [assess(d["ret"][a:b], {k: d[k][a:b] for k in names})]]


def work(job):
    import torch
    torch.set_num_threads(1)
    draw, c0, part, S = job
    which = {c0: (TEACH if part == "teach" else CASES)[c0]}
    out = []
    for c, d, names in cases(draw, which):
        for i, (a, b, e) in enumerate(E.refits(d["days"])):
            y, v = d["ret"][b:e], d["ret"][b - VAL:b]
            q = assess(d["ret"][a:b], {k: d[k][a:b] for k in names})
            row = {"draw": draw, "case": c, "half": i, "pattern": pattern(q), "advised": q["advised"], "walk": float(abs(y).sum()), "walk_val": float(abs(v).sum()), "error": {}, "error_val": {}}
            if row["pattern"]:
                for k, p in three(d, q, S, draw, a, b, e).items():
                    row["error"][k] = float(abs(y - p).sum())
                if part != "teach":
                    for k, p in three(d, q, S, draw, a, b - VAL, b).items():
                        row["error_val"][k] = float(abs(v - p).sum())
            if part != "teach":
                sets = {"none": [], "all": names} | {k: [k] for k in names}
                for m in ("linear", "xgb"):
                    for s, cov in sets.items():
                        row["error"][f"{m}__{s}"] = float(abs(y - forecast(d, m, cov, S, draw, a, b, e)).sum())
                        row["error_val"][f"{m}__{s}"] = float(abs(v - forecast(d, m, cov, S, draw, a, b - VAL, b)).sum())
                o = list(ORACLE.get(c, which[c][1]))
                row["error"]["oracle"] = row["error"][f"xgb__{o[0]}"] if len(o) == 1 else row["error"]["xgb__none"] if not o else float(abs(y - forecast(d, "xgb", o, S, draw, a, b, e)).sum())
            out.append(row)
    return out


if __name__ == "__main__":
    cfg, out, t0 = json.loads(Path(os.environ["RW_CONFIG"]).read_text(encoding="utf-8")), Path(os.environ["RW_RUN_DIR"]), time.time()
    S = {"xgb": json.loads((E.ROOT / "configs/matched_refit_settings.json").read_text(encoding="utf-8"))["common"]["xgb"], "linear": cfg["linear"]}
    rows = []
    with ProcessPoolExecutor(cfg["workers"]) as ex:
        jobs = [(k, c, cfg["part"], S) for k in cfg["draws"] for c in (TEACH if cfg["part"] == "teach" else CASES)]
        for r in ex.map(judge, cfg["draws"]) if cfg["part"] == "judge" else ex.map(work, jobs):
            rows += r
            print(r[0]["draw"], r[0]["case"], f"{time.time() - t0:.0f} s", flush=True)
    (out / "rows.json").write_text(json.dumps(rows), encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps({"metrics": {"rows": len(rows), "advised_share": float(np.mean([bool(r["advised"]) for r in rows]))}}), encoding="utf-8")

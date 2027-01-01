"""S13, T6 (SYNTHETIC): the question of T5 on series matched to Bitcoin. Every day keeps the size of its real move; only the direction is made.
Plan and rules: 05_methodology/information_vs_capability_plan.md, section 14. Usage inside a run (key `part`), or: matched.py freeze <run id>"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

import engine as E

FORMS, N, TEST = ("linear", "curved", "pair"), 731, 1096
FROZEN = E.ROOT / "configs/matched_settings.json"


def bitcoin():
    """Real daily returns 2020-01-01 to 2024-12-31, and the two days before."""
    y = E.load_yahoo(updated=True)
    a, b = y["date"].index(E.START), y["date"].index(E.TEST_END) + 1
    r = E.log_returns(y["close"])[a - 2:b]
    assert np.isfinite(r).all() and (r != 0).all() and b - a == N + TEST
    return y["date"][a:b], r


def make(form, hit, draw):
    """`hit` is the chance that a day moves in the direction the rule names; .5 means a random direction. The sizes are those of Bitcoin, day by day.
    linear: same direction as yesterday. curved: up after a large move, down after a small one. pair: up if the last two moves were alike in size, else down.
    `signal` is the forecast with the lowest expected absolute error for someone who knows the rule, `hit` and the overall distribution of sizes."""
    days, real = bitcoin()
    if form == "real":
        return {"days": days, "ret": real[2:], "signal": np.zeros(len(days))}
    size, r = abs(real), np.random.default_rng([9500 + draw, FORMS.index(form)])
    big, right = size > np.median(size), r.random(len(size)) < hit
    s, g = np.where(r.random(len(size)) < .5, 1., -1.), np.zeros(len(size))
    for t in range(2, len(size)):
        g[t] = s[t - 1] if form == "linear" else (1. if big[t - 1] else -1.) if form == "curved" else (1. if big[t - 1] == big[t - 2] else -1.)
        s[t] = g[t] if right[t] else -g[t]
    return {"days": days, "ret": (size * s)[2:], "signal": (np.quantile(size, 1 - .5 / hit) if hit > .5 else 0.) * g[2:]}


def tune(cfg, seed):
    """Draw 0, a hit rate of 65%, the last 184 of the 731 days for validation. No test day is used."""
    rows = []
    for name in cfg["models"]:
        for form in cfg["forms"]:
            d = make(form, .65, 0)
            for c in E.search_space(name):
                p = E.forecast(d, name, c, "P", seed, 0, 547, N)
                rows.append({"model": name, "case": form, "setting": c, "mae": float(abs(d["ret"][547:N] - p).mean())})
            print(name, form, flush=True)
    return rows


def study(cfg, draw, S):
    out, m = {}, {}
    for form, hit in [(f, h) for f in cfg["forms"] for h in cfg["hits"]] + [("real", .5)]:
        d, k = make(form, hit, draw), f"{form}__{hit}"
        y = d["ret"][N:]
        out[k + "__true"], out[k + "__signal"], out[k + "__before"] = y, d["signal"][N:], d["ret"][N - 1:N]
        for name in cfg["models"]:
            t = time.perf_counter()
            # Bitcoin itself is forecast with the settings of the linear form, as is its closest comparison (linear, 50%)
            p = E.tirex(d, S["tirex"]["context"], "P", N, N + cfg["days"]) if name == "tirex" else E.forecast(d, name, S[name]["linear" if form == "real" else form], "P", draw, 0, N, N + TEST)
            assert np.isfinite(p).all()
            out[f"{k}__{name}"] = p
            m[f"{k}__{name}_gain_pct"] = float(100 * (1 - abs(y[:len(p)] - p).mean() / abs(y[:len(p)]).mean()))
            print(k, name, f"{time.perf_counter() - t:.0f} s", flush=True)
    return out, m


def freeze(run):
    if FROZEN.exists():
        sys.exit("settings are already frozen")
    rows = json.loads((E.ROOT / f"runs/{run}/trials.json").read_text(encoding="utf-8"))
    S = {"source_run": run, "rule": "lowest validation MAE, first on ties; TiRex-2 keeps the context of the main study"}
    for name in dict.fromkeys(r["model"] for r in rows):
        S[name] = {f: min((r for r in rows if (r["model"], r["case"]) == (name, f)), key=lambda r: r["mae"])["setting"] for f in FORMS}
    S["tirex"] = {"context": json.loads((E.ROOT / "configs/protocol_e_settings.json").read_text(encoding="utf-8"))["tirex"]["context"]}
    FROZEN.write_text(json.dumps(S, indent=1), encoding="utf-8")
    print(json.dumps(S))


if __name__ == "__main__":
    if sys.argv[1:2] == ["freeze"]:
        sys.exit(freeze(sys.argv[2]))
    import torch
    torch.set_num_threads(int(os.environ.get("E_THREADS", "4")))
    cfg, seed, out = json.loads(Path(os.environ["RW_CONFIG"]).read_text(encoding="utf-8")), int(os.environ["RW_SEED"]), Path(os.environ["RW_RUN_DIR"])
    if cfg["part"] == "tune":
        rows = tune(cfg, seed)
        (out / "trials.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
        metrics = {f"{m}_{f}_best_mae": min(r["mae"] for r in rows if (r["model"], r["case"]) == (m, f)) for m in cfg["models"] for f in cfg["forms"]}
    else:
        arrays, metrics = study(cfg, seed, json.loads(FROZEN.read_text(encoding="utf-8")))
        np.savez_compressed(out / "predictions.npz", **arrays)
    (out / "metrics.json").write_text(json.dumps({"metrics": metrics}, indent=1), encoding="utf-8")

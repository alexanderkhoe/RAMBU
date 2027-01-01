"""EXP-034 (SYNTHETIC): main test of the model choice of RAMBU. Plan: 05_methodology/rambu_covariate_plan.md, section 16.
Usage inside a run; part: tune, learn or judge. Outside a run: rambu_choice.py freeze"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import engine as E
from covariate_library import library
from rambu2 import VAL, forecast as rambu2_forecast
from rambu3 import assess
from rambu_full import CASES, TEACH, cases, pattern, with_features

TRAINED = ("rf", "linear", "xgb", "tide", "lstm", "nbeats", "tft")
FORM = {"strong": [["strong"]], "curved": [["curved", "curved"]], "flip": [["flip_signal", "x", "state_flip"]], "price B": []}  # planted pattern of the teaching cases
SETTINGS = E.ROOT / "configs/rambu_choice_settings.json"


def space(name):
    if name == "linear":
        return [{"window": w, "penalty": p} for w in (7, 14, 30) for p in (.001, .003, .01, .03)]
    return E.search_space({"rf": "xgbrf"}.get(name, name))


def predict(d, name, c, keep, seed, a, b, e):
    """Forecasts of days b..e-1, trained on a..b-1, from the price and the series `keep`."""
    feat = "+".join(keep)
    E.FEATURES.setdefault(feat, tuple(keep))
    if name == "linear":
        return rambu2_forecast(d, "linear", keep, {"linear": c}, seed, a, b, e)
    if name == "tirex":
        from known import tirex_known
        return tirex_known({k: v[a:e] for k, v in d.items()}, c["context"], feat, b - a, e - a)
    if name == "tft":
        import torch
        from darts.models import TFTModel
        y, x, m, s = E.design(d, feat, a, b)
        model = TFTModel(input_chunk_length=c["window"], output_chunk_length=1, hidden_size=c["width"] // 2, lstm_layers=1, num_attention_heads=4, dropout=c["dropout"], add_relative_index=True, n_epochs=c["epochs"],
                         batch_size=32, optimizer_kwargs={"lr": c["lr"]}, loss_fn=torch.nn.L1Loss(), random_state=seed, pl_trainer_kwargs=E._trainer())
        ys, xs = E._series(d["days"][:e], y[:e]), E._series(d["days"][:e], x[:e])
        model.fit(ys[a:b], past_covariates=xs[a:b])
        return E._rolling(model, ys, xs, b, e, d) * s + m
    return E.forecast(d, {"rf": "xgbrf"}.get(name, name), c, feat, seed, a, b, e)


def tune(job):
    """One setting on the last 184 days of 2021; no day of 2022 or later is used."""
    name, i, case, draw = job
    P, X, _ = library(draw)
    d = {"days": P["days"], "ret": P[TEACH[case][0]]} | {k: X[k] for k in TEACH[case][1]}
    a, b, _ = E.refits(P["days"])[0]
    f, keep = with_features(d, FORM[case], a, b - VAL)
    t, y = time.perf_counter(), d["ret"][b - VAL:b]
    p = predict(f, name, space(name)[i], keep, draw, a, b - VAL, b)
    return {"model": name, "setting": i, "case": case, "draw": draw, "error": float(abs(y - p).sum()), "walk": float(abs(y).sum()), "seconds": time.perf_counter() - t}


def work(job):
    """All models on one case and half-year. Input: the features RAMBU keeps or, where it advises the random walk, all covariates offered."""
    part, case, draw, half, models, S = job
    _, d, names = next(cases(draw, {case: (TEACH if part == "learn" else CASES)[case]}))
    a, b, e = E.refits(d["days"])[half]
    q = assess(d["ret"][a:b], {k: d[k][a:b] for k in names})
    way, y = pattern(q), d["ret"][b:e]
    row = {"part": part, "case": case, "draw": draw, "half": half, "pattern": way, "advised": q["advised"], "days": len(y), "walk": float(abs(y).sum()), "error": {}, "right": {}, "seconds": {}}
    f, keep = with_features(d, q["kept"], a, b) if way else (d, names)
    todo = {m: (m, f, keep) for m in models if way or part == "judge"}
    if part == "judge" and "rf" in models:
        todo["rf__all"] = ("rf", d, names)
    for k, (m, data, use) in todo.items():
        t = time.perf_counter()
        if k == "rf__all" and not way:
            p = row["_"]
        else:
            p = predict(data, m, S[m], use, draw, a, b, e)
        if m == "rf" and k == "rf":
            row["_"] = p
        row["error"][k], row["right"][k], row["seconds"][k] = float(abs(y - p).sum()), int((np.sign(p) == np.sign(y)).sum()), time.perf_counter() - t
    row.pop("_", None)
    return row


def run(job):
    import torch
    torch.set_num_threads(int(os.environ.get("E_THREADS", "1")))
    return tune(job[1:]) if job[0] == "tune" else work(job)


def freeze():
    if SETTINGS.exists():
        sys.exit("settings are already frozen")
    R = [r for p in sorted((E.ROOT / "runs").glob("EXP-034-R*/rows.json")) for r in json.loads(p.read_text(encoding="utf-8")) if "setting" in r]
    S, val = {}, {}
    for m in TRAINED:
        s = [np.mean([r["error"] / r["walk"] for r in R if r["model"] == m and r["setting"] == i]) for i in range(12)]
        assert all(sum(r["model"] == m and r["setting"] == i for r in R) == 12 for i in range(12))
        S[m], val[m] = space(m)[int(np.argmin(s))], [float(100 * (1 - v)) for v in s]
    S["tirex"] = {"context": json.loads((E.ROOT / "configs/protocol_e_settings.json").read_text(encoding="utf-8"))["tirex"]["context"]}
    SETTINGS.write_text(json.dumps({"rule": "lowest error relative to the random walk on the last 184 days of 2021, mean over four cases and draws 121 to 123", "settings": S, "validation_gain_pct": val}, indent=1), encoding="utf-8")
    for m in S:
        print(m, S[m], round(max(val.get(m, [0])), 2))


if __name__ == "__main__":
    if sys.argv[1:2] == ["freeze"]:
        sys.exit(freeze())
    cfg, out, t0 = json.loads(Path(os.environ["RW_CONFIG"]).read_text(encoding="utf-8")), Path(os.environ["RW_RUN_DIR"]), time.time()
    if cfg["part"] == "tune":
        jobs = [("tune", m, i, c, k) for m in cfg["models"] for i in range(12) for c in TEACH for k in cfg["draws"]]
    else:
        S = json.loads(SETTINGS.read_text(encoding="utf-8"))["settings"]
        jobs = [(cfg["part"], c, k, h, cfg["models"], S) for k in cfg["draws"] for c in cfg.get("cases") or (TEACH if cfg["part"] == "learn" else CASES) for h in range(6)]
    rows = []
    with ProcessPoolExecutor(cfg["workers"]) as ex:
        for r in ex.map(run, jobs):
            rows.append(r)
            if len(rows) % 24 == 0:
                print(len(rows), "of", len(jobs), f"{time.time() - t0:.0f} s", flush=True)
                (out / "rows_partial.json").write_text(json.dumps(rows), encoding="utf-8")
    (out / "rows.json").write_text(json.dumps(rows), encoding="utf-8")
    (out / "rows_partial.json").unlink(missing_ok=True)
    (out / "metrics.json").write_text(json.dumps({"metrics": {"rows": len(rows), "seconds": time.time() - t0}}), encoding="utf-8")

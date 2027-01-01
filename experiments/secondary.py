"""Secondary metrics and planned robustness checks for Protocol E. No significance claims. Usage: secondary.py <out.json> <run folder>..."""
import json
import sys
from pathlib import Path

import numpy as np

from stats import block_interval, hac

runs = [dict(np.load(Path(p) / "predictions.npz")) for p in sys.argv[2:]]
r0, preds = runs[0], {}
for r in runs:
    assert np.array_equal(r["true"], r0["true"])
    for k in r:
        if "_" in k and k not in ("lvol_origin", "close_origin"):
            preds.setdefault(k, []).append(r[k])
true, c, n = r0["true"], r0["close_origin"], len(r0["true"])
price, year = c * np.exp(true), np.array([d[:4] for d in r0["dates"]])


def metrics(p):
    q = c * np.exp(p)
    moved = p != 0
    return {"mae": abs(true - p).mean(), "rmse": ((true - p) ** 2).mean() ** .5, "price_mae": abs(price - q).mean(), "price_mape_pct": 100 * (abs(price - q) / price).mean(),
            "mase": abs(true - p).mean() / abs(true).mean(), "direction": float((np.sign(p) == np.sign(true))[moved].mean()) if moved.any() else None, "bias": (p - true).mean(), "sd_forecast": p.std()}


out = {"days": n, "share_up_days": float((true > 0).mean()), "random_walk": metrics(np.zeros(n)), "drift": metrics(r0["drift"]), "models": {}, "sentiment_given_volatility": {}, "by_year_gain_pct": {}}
for k, v in preds.items():
    m = [metrics(p) for p in v]
    out["models"][k] = {q: float(np.mean([x[q] for x in m])) for q in m[0]} | {"mae_by_seed": [x["mae"] for x in m]}
L = {k: np.mean([abs(true - p) for p in v], 0) for k, v in preds.items()}
for m in sorted({k.split("_")[0] for k in preds}):
    for name, a, b in (("PSV_vs_PV", "PV", "PSV"), ("PS_vs_P", "P", "PS"), ("PV_vs_P", "P", "PV")):
        x, y = L[f"{m}_{a}"], L[f"{m}_{b}"]
        out["sentiment_given_volatility"][f"{m}_{name}"] = {"gain_pct": float(100 * (x - y).mean() / x.mean()), "hac_t": hac(x - y)[2],
            **{f"interval_block{k}": block_interval(lambda i: 100 * (x - y)[i].mean() / x[i].mean(), n, k, 2000) for k in (10, 20, 40)},
            "gain_by_seed_pct": [float(100 * (abs(true - p) - abs(true - q)).mean() / abs(true - p).mean()) for p, q in zip(preds[f"{m}_{a}"], preds[f"{m}_{b}"])]}
    out["by_year_gain_pct"][m] = {y: {f: float(100 * (1 - L[f"{m}_{f}"][year == y].mean() / abs(true)[year == y].mean())) for f in ("P", "PS", "PV", "PSV")} for y in sorted(set(year))}
Path(sys.argv[1]).write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")

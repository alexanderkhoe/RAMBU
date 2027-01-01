"""Walk-forward forecasts for 2022-2024 with frozen settings. Confirmatory: rw.py refuses to start it before Gates B and C."""
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from engine import FEATURES, ROOT, TEST_END, forecast, load_data, refits, tirex

if __name__ == "__main__":
    torch.set_num_threads(int(os.environ.get("E_THREADS", "4")))
    cfg, seed, out = json.loads(Path(os.environ["RW_CONFIG"]).read_text(encoding="utf-8")), int(os.environ["RW_SEED"]), Path(os.environ["RW_RUN_DIR"])
    frozen = json.loads((ROOT / "configs" / cfg.get("settings", "protocol_e_settings.json")).read_text(encoding="utf-8"))
    data = load_data(TEST_END)
    parts = refits(data["days"])
    b, e = parts[0][1], parts[-1][2]
    true, preds, metrics = data["ret"][b:e], {}, {"naive_mae": float(abs(data["ret"][b:e]).mean()), "test_days": e - b}
    for name in cfg["models"]:
        for feat in FEATURES:
            t, c = time.perf_counter(), frozen[name] if name == "tirex" else frozen[name][feat]
            p = tirex(data, c["context"], feat, b, e) if name == "tirex" else np.concatenate([forecast(data, name, c, feat, seed, *q) for q in parts])
            assert len(p) == e - b and np.isfinite(p).all()
            preds[f"{name}_{feat}"], metrics[f"{name}_{feat}_mae"] = p, float(abs(true - p).mean())
            print(name, feat, f"{time.perf_counter() - t:.0f} s", flush=True)
    drift = np.concatenate([np.full(z - y, data["ret"][x:y].mean()) for x, y, z in parts])
    np.savez_compressed(out / "predictions.npz", dates=np.array([str(d) for d in data["days"][b:e]]), true=true, drift=drift, lvol_origin=data["lvol"][b - 1:e - 1], close_origin=data["close"][b - 1:e - 1], **preds)
    (out / "metrics.json").write_text(json.dumps({"metrics": metrics}, indent=1), encoding="utf-8")

"""Does TiRex-2 depend on the random seed when it forecasts? 20 days, sentiment and volatility as inputs, five seeds. 2027-01-01: largest difference 0.0. Usage: tirex_seed_check.py <folder of engine.py>"""
import sys, random, logging
sys.path.insert(0, sys.argv[1])
import numpy as np, torch
import engine as E
d = E.load_data(E.TEST_END); b = E.refits(d["days"])[0][1]; e = b + 20
q = {k: v[:e] for k, v in d.items()}; import inspect
feat = "PSV"; out = []
for s in (42, 123, 456, 789, 2026):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    out.append(np.asarray(E.tirex(q, 256, feat, b, e), float))
print("days", len(out[0]), "spread of forecasts", out[0].std(), "| largest difference over five seeds:", max(np.abs(o - out[0]).max() for o in out))

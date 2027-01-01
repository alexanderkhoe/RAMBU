"""Checks of EXP-055 on random numbers that are not judged (families 6397 and 6399)."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import advice_forecast as F  # noqa: E402

D = F.real()


def test_planting():
    got = {c: [] for c in F.CASES}
    for c in F.CASES:
        for h in range(6):
            a, b, e = F.E.refits(D["days"])[h]
            side = {k: np.where(D[k][a:e] > np.median(D[k][a:b]), 1., -1.) for k in F.MAIN}
            want = {"lvol": side["lvol"], "both": side["sent"] * side["lvol"]}.get(F.CASES[c][0], side["sent"])
            for k in range(20):
                x = F.plant(D, c, h, k, 6397)
                assert np.allclose(abs(x["ret"]), abs(D["ret"])) and all((x[q] == D[q]).all() for q in F.MAIN)
                got[c].append([(np.sign(x["ret"][a:e])[1:] == want[:-1])[s].mean() for s in (slice(0, 364), slice(366, 730), slice(731, None))])
    for c, (kind, hit) in F.CASES.items():
        first, second, test = 100 * np.mean(got[c], 0)
        later = 50 if kind == "vanished" else hit
        assert abs(first - hit) < 1.5 and abs(second - later) < 1.5 and abs(test - later) < 1.5, (c, first, second, test)


def test_no_day_after_the_decision_is_used():
    S = json.loads((F.E.ROOT / "configs/rambu_choice_settings.json").read_text(encoding="utf-8"))["settings"]
    a, b, e = F.E.refits(D["days"])[2]
    x = F.plant(D, "BP06", 2, 0, 6397)
    y = {k: v.copy() if k != "days" else v for k, v in x.items()}
    for k in ("ret", *F.MAIN):
        y[k][b:] = 9.
    assert F.trial(x, 2, S, 1) == F.trial(y, 2, S, 1)


def test_decisions():
    r = {"case": "BP05", "trial": {"price": [9., .3], "sent": [7., .02], "lvol": [9., .4], "both": [8., .001]}, "trial walk": 8.5, "advised": "sent", "strength": .03}
    assert F.decide(r) == {"always": "rf both", "usual trial": "rf sent", "strict trial": None, "RAMBU": "rf sent", "RAMBU, no limits": "rf sent", "right answer": "rf sent"}
    assert F.decide(r | {"strength": .015})["RAMBU"] == "linear sent"
    assert F.decide(r | {"trial walk": 6., "advised": None, "strength": 0.})["usual trial"] is None and F.decide(r | {"advised": None})["RAMBU"] is None


def test_gain_by_hand():
    base = {"case": "BP05", "rep": 1, "trial": {k: [9., .3] for k in F.SETS}, "trial walk": 8., "advised": "sent", "strength": .03, "walk": [10., 20.], "error": {"rf sent": [9., 19.], "rf both": [11., 21.]}}
    R = [base, base | {"advised": None}]
    assert np.isclose(F.gains(R, "RAMBU"), 5.) and np.isclose(F.gains(R, "always"), -10.) and np.isclose(F.gains(R, "usual trial"), 0.) and np.isclose(F.gains(R, "RAMBU", 1), 2.5)


if __name__ == "__main__":  # pytest is not installed here
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("pass", name)

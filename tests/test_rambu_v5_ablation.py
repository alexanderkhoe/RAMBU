"""Checks of the ablation code of EXP-052 on development draws and made-up series only (SYNTHETIC)."""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import rambu_v5 as R5  # noqa: E402
import rambu_v5_ablation as B  # noqa: E402
import v5_weak as H  # noqa: E402
from rambu_v5_test import WEAK, path5  # noqa: E402

near = lambda s, t: all(a[0] == b[0] and a[2] == b[2] and np.isclose(a[1], b[1]) for a, b in zip(s[0], t[0])) and np.allclose(s[1], t[1])


def test_full_version_is_v5():
    for f in (H.nothing, H.hint, H.delay1, H.q50, H.h60):
        for k in range(5):
            ret, cov = f(np.random.default_rng([5700, k]), 731)
            assert near(B.path(ret, cov), path5(ret, cov))
            assert R5.K == 4


def test_each_part_does_what_it_says():
    ret, cov = H.q50(np.random.default_rng([5700, 0]), 731)
    assert all(s[2] for s in B.path(ret, cov, check=False)[0]) and not all(s[2] for s in B.path(ret, cov)[0])
    assert all(p == (1., False) for p in B.path(ret, cov, pair=False)[1])
    s = B.path(ret, cov, take=False)
    assert len({p for p, _ in s[1]}) == 1  # nothing taken out: the pair never changes
    assert np.isclose(B.usual({}), .01) and np.isclose(B.usual({"before": False, "pair": False}), .025) and np.isclose(B.usual(B.VERSIONS["without entropy"]), .0125)
    y = np.sign(ret)
    u = np.argsort(np.argsort(cov["sent"]))  # level only, yesterday: p of the correlation with the cosine of the rank
    c = np.cos(np.pi * (u + .5) / len(u))[4:-1]
    r = np.corrcoef(c, y[5:])[0, 1]
    from scipy.stats import chi2
    t = dict((k, p) for k, p, _ in B.path(ret, cov, past=False, take=False, K=1, pair=False, before=False)[0])
    assert np.isclose(t["sent"], chi2.sf((len(y) - 6) * r * r, 1), rtol=1e-6)


def test_hints_are_lost_where_expected():
    right = lambda f, **o: np.mean([B.advice(*B.path(*f(np.random.default_rng([5700, k]), 731), **o), B.usual(o)) == ["sent"] for k in range(20)])
    assert right(H.delay1) > .8 and right(H.delay1, before=False) < .2


def test_judging_runs_on_development_draws():
    jobs = [("calibrate", "none", k, h) for k in range(90, 94) for h in range(6)] + [("evaluate", c, k, h) for c in B.ALL for k in (90, 91) for h in range(6)] + [("linked", c, k, h) for c in B.LINKED for k in (90, 91) for h in range(6)] + [("late", c, k, 0) for c in B.LATE for k in (9990, 9991)]
    t, R = time.time(), {}
    for j in jobs:
        r = json.loads(json.dumps(B.work(j)))
        R.setdefault(r.pop("part"), {})[r["case"], r["draw"], r["half"]] = r
    print(f"{1000 * (time.time() - t) / len(jobs):.0f} ms per half-year, {len(json.dumps(r))} characters")
    q = {w: B.limit(list(R["calibrate"].values()), w) for w in B.VERSIONS}
    T = B.scores(R, q)
    assert all(len(T["v5"][c]) == 2 for c in [*B.ALL, *B.LINKED, *B.LATE]) and len(WEAK) == 3


def test_strength():
    F = [{"draw": k, "walk": 10., "S": s, "use": s > 0, "error": dict.fromkeys(B.TRAINED, 9. if s > .25 else 11.)} for k in (1, 2, 3) for s in (0., .005, .3)]
    x = B.strength(F)
    assert np.allclose(x["groups, without"]["dense"][0], 0) and np.allclose(x["groups, with"]["dense"][0], 3.333) and np.allclose(x["ways to act"]["chosen by strength"][0], 3.333) and np.allclose(x["ways to act"]["always random forest"][0], -3.333)


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("ok", n)

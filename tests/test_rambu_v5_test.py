"""Checks of the judging code of EXP-048 on development draws only (SYNTHETIC)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import rambu_v5 as R5  # noqa: E402
import rambu_v5_test as T  # noqa: E402
import v5_weak as H  # noqa: E402


def test_path_equals_assess_at_other_limits():
    keep = R5.ALPHA
    for f in (H.nothing, H.hint, H.delay1, H.q50, H.h60, H.volholds):
        for k in range(6):
            ret, cov = f(np.random.default_rng([5700, k]), 731)
            s = T.path5(ret, cov)
            for c in (.2, 1., 8.):
                n = next((i for i, q in enumerate(s[0]) if q[1] >= c * T.USUAL), len(s[0]))
                assert n <= 2 and len(s[1]) == 3
            assert T.advice(*s, T.USUAL) == R5.assess(ret, cov)["advised"]
    assert R5.ALPHA == keep


def test_work_on_development_draws():
    for j in (("evaluate", "sentiment 70", 90, 0), ("linked", "linked 0.5 70", 91, 3), ("late", "two days back", 9999, 0)):
        r = T.work(j)
        assert len(r["advice"]["v5"]) == len(r["advice"]["v4"]) == len(T.GRID) and r["S"] >= 0


def test_gain():
    R = [{"draw": 1, "walk": 10., "error": {"a": 9., "b": 11.}}, {"draw": 1, "walk": 10., "error": {"a": 8., "b": 10.}}]
    assert np.allclose(T.gain(R, ["a"], lambda r: True), [15.]) and np.allclose(T.gain(R, ["a", "b"], lambda r: True), [5.])


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("ok", n)

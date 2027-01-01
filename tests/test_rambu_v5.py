"""Checks of the candidate RAMBU v5 on made-up series (SYNTHETIC)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import rambu_v5 as R  # noqa: E402
import v5_weak as H  # noqa: E402
from v4_weak import size, told  # noqa: E402


def share(f, want, n=731, reps=60):
    return np.mean([R.assess(*f(np.random.default_rng([5300, k]), n))["advised"] == want for k in range(reps)])


def test_no_hint_rarely_advised():
    assert share(H.nothing, []) >= .87


def test_yesterday_and_days_before():
    assert share(H.hint, ["sent"]) >= .88
    assert share(H.delay1, ["sent"]) >= .88


def test_volatility():
    assert share(H.volholds, ["lvol"]) >= .85


def test_product():
    def f(r, n):
        c = {"sent": r.normal(size=n), "lvol": r.normal(size=n)}
        return told(r, np.sign(c["sent"] * c["lvol"]), .7) * size(r, n), c
    assert share(f, ["lvol", "sent"]) >= .9


def test_gone_link_mostly_refused():
    assert share(H.q50, []) >= .7


def test_no_look_ahead():
    """The last values of the covariates are known only after the last direction, so they must not matter to the test beyond their ranks."""
    ret, cov = H.hint(np.random.default_rng(1), 731)
    more = {k: np.r_[c[:-1], np.sort(c)[-2] if c[-1] == c.max() else c[-1]] for k, c in cov.items()}
    assert R.assess(ret, cov)["advised"] == R.assess(ret, more)["advised"]


def test_same_answer_twice_and_scale_free():
    ret, cov = H.hint(np.random.default_rng(2), 731)
    a, b = R.assess(ret, cov), R.assess(3 * ret, {k: np.exp(c / 10) for k, c in cov.items()})
    assert a["advised"] == b["advised"] and abs(a["strength"] - b["strength"]) < 1e-9

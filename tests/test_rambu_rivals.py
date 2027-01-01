import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import rambu_rivals as R  # noqa: E402


def test_clark_west_by_hand():
    y, s, b = np.array([1., -1, 1, 1]), np.zeros(4), np.array([.5, -.5, .5, -.5])
    f = np.array([1 - .25 + .25] * 3 + [1 - 2.25 + .25])
    assert abs(R.clark_west(y, s, b) - R.norm.sf(f.mean() / (f.std(ddof=1) / 2))) < 1e-12


def test_wald_size_and_power():
    r = np.random.default_rng(1)
    p = lambda w: np.mean([R.wald(np.ones((700, 1)), c := r.normal(size=(700, 2)), np.sign(w * c[:, 0] + r.normal(size=700))) < .05 for _ in range(400)])
    assert abs(p(0) - .05) < .03 and p(.3) > .95


def test_past_has_no_same_day():
    assert (R.past(np.arange(10.), 2)[0] == [4, 3]).all()  # day 5 sees days 4 and 3


def test_answers():
    assert R.answer("none", 0) == [] and R.answer("sentiment 55", 0) is None and R.answer("both 70", 5) == ["lvol", "sent"]
    assert R.answer("vanished", 1) == ["sent"] and R.answer("vanished", 2) == [] and R.answer("sentiment 52", 0) == []


def test_all_find_a_strong_link():
    S = {"depth": 6, "leaf": 20, "share": .6}
    q = R.work(("sentiment 80", 99, 3, S))["advised"]
    assert all("sent" in v for v in q.values()), q
    q = R.work(("both 80", 99, 3, S))["advised"]
    assert all(q[w] == ["lvol", "sent"] for w in ("rambu", "granger_product", "maps")), q

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import engine as E  # noqa: E402
import two_covariates as T  # noqa: E402

R = E.load_data(E.TEST_END)


def test_like_bitcoin():
    d = T.make("none", 1)
    assert d["days"] == R["days"] and np.allclose(abs(d["ret"]), abs(R["ret"]))
    assert np.allclose(d["lvol"][40:], np.log(E.rolling_std(d["ret"], 30))[40:])  # same function as on Bitcoin
    assert np.corrcoef(d["lvol"], R["lvol"])[0, 1] > .9
    assert np.allclose(np.quantile(d["sent"], [.1, .5, .9]), np.quantile(R["sent"], [.1, .5, .9]), atol=.03)
    assert abs(np.corrcoef(d["sent"][1:], d["sent"][:-1])[0, 1]) < .1


def test_planted_strength():
    for c, h in (("sentiment 70", .7), ("volatility 70", .7), ("both 70", .7), ("both 55", .55)):
        v = [np.mean(np.sign(d["ret"][1:]) == d["told"][1:]) for d in (T.make(c, k) for k in range(1, 7))]
        assert abs(np.mean(v) - h) < .015, (c, v)
    d = T.make("both 80", 1)  # what was told for day t is read on day t-1
    assert (d["told"][1:] == d["high_vol"][:-1] * d["high_sent"][:-1]).all()


def test_broken_conditions():
    q = lambda c, f: np.mean([f(T.make(c, k)) for k in range(1, 5)])
    s = lambda d: np.sign(d["ret"])
    assert abs(q("follows the price", lambda d: np.mean(s(d) == d["high_sent"])) - .8) < .02
    assert abs(q("follows the price", lambda d: np.mean(s(d)[1:] == d["high_sent"][:-1])) - .5) < .02
    assert abs(q("size only", lambda d: np.mean(s(d)[1:] == d["high_sent"][:-1])) - .5) < .02
    assert abs(q("already in the price", lambda d: np.mean(s(d)[1:] == s(d)[:-1])) - .7) < .02
    late = np.array([x >= T.BREAK for x in R["days"]])[1:]
    assert abs(q("vanished", lambda d: np.mean((s(d)[1:] == d["high_sent"][:-1])[late])) - .5) < .025
    assert abs(q("vanished", lambda d: np.mean((s(d)[1:] == d["high_sent"][:-1])[~late])) - .75) < .025

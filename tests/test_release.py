"""Checks of the package: the one-file method equals the code of the experiments, stored series equal the generator, and stored answers come out again."""
import gzip
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]
import engine as E  # noqa: E402
import rambu  # noqa: E402
import rambu_v5 as R5  # noqa: E402
import synthetic_store as S  # noqa: E402
from two_covariates import make  # noqa: E402

MAIN = ("sent", "lvol")
CASES = ("none", "sentiment 60", "volatility 70", "both 70", "vanished", "already in the price", "unforeseen 70", "linked 0.8 70")


def halves(d):
    for h, (a, b, _) in enumerate(E.refits(d["days"])):
        yield h, d["ret"][a:b], {k: d[k][a:b] for k in MAIN}


def test_one_file_equals_experiments():
    for c in CASES:
        for h, ret, cov in halves(make(c, 275)):
            x, y = R5.assess(ret, cov), rambu.assess(ret, cov)
            assert x["advised"] == y["advised"] and np.isclose(x["strength"], y["strength"], rtol=1e-12, atol=0)
            assert {k: v["p"] for k, v in x["report"].items()} == {k: v["p"] for k, v in y["report"].items()}


def test_bitcoin_as_stored():
    res = json.loads((ROOT / "results/rambu_v5_bitcoin.json").read_text(encoding="utf-8"))["advice"]
    d = E.load_data(E.TEST_END)
    for h, ret, cov in halves(d):
        a, b, _ = E.refits(d["days"])[h]
        y = rambu.assess(ret, cov)
        want = res[str(d["days"][b])]
        assert y["advised"] == want["advised"] and np.isclose(y["strength"], want["strength"], atol=1e-12)


def test_stored_series_equal_generator():
    for name in ("testing", "ablation", "comparison", "new_draws", "no_hint"):
        pairs = S.draws(name)
        for c, k in pairs[:: max(1, len(pairs) // 12)]:
            a, b = S.load(name, c, k), make(c, k)
            assert np.array_equal(a["ret"], b["ret"]) and np.allclose(a["lvol"], b["lvol"], atol=1e-12) and np.allclose(a["sent"], b["sent"], atol=1e-6)


def test_stored_answers_come_out_again():
    rows = json.loads(gzip.decompress((ROOT / "runs/EXP-048-R001/rows.json.gz").read_bytes()))
    want = {(r["case"], r["draw"], r["half"]): r for r in rows if r["part"] in ("evaluate", "linked")}
    for c in CASES:
        for h, ret, cov in halves(S.load("testing", c, 300)):
            y = rambu.assess(ret, cov)
            assert "+".join(y["advised"]) == want[c, 300, h]["advice"]["v5"][-1]
            assert np.isclose(y["strength"], want[c, 300, h]["S"], atol=1e-4)  # stored sentiment is rounded, see the dataset card

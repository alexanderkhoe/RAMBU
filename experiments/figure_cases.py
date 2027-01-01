"""Counts behind Figure 3: what makes each synthetic case hard (SYNTHETIC). One case of every kind of SC01 to SC30, counted from the series of two_covariates.py, draws 1 to 40 (development draws); nothing is fitted or judged.
The figure is drawn by figures_v09.py. Output: results/figures/ijies_cases_SYNTHETIC.json"""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

DRAWS, BINS = range(1, 41), 10
CASES = ("none", "sentiment 70", "volatility 70", "both 70", "extreme 70", "unforeseen 70", "sentiment 52", "follows the price", "size only", "already in the price", "vanished", "two islands 70", "skewed wave 70", "local 70", "extreme with volatility 70")


def count(job):
    """Counts of days and of rising next days, by place of the sentiment and by a second state."""
    from scipy.stats import rankdata

    from two_covariates import LONG, make, real
    case, draw = job
    d = make(case, draw)
    up, n = d["ret"] > 0, len(d["ret"])
    place = np.minimum(((rankdata(d["sent"]) - .5) / n * BINS).astype(int), BINS - 1)[:-1]
    if case in ("both 70", "extreme with volatility 70"):
        group, hit = (d["high_vol"][:-1] > 0).astype(int), up[1:]
    elif case == "already in the price":
        group, hit = up[:-1].astype(int), up[1:]
    elif case == "follows the price":  # 0 next day, 1 the same day
        return case, np.stack([np.stack([np.bincount(place, minlength=BINS), np.bincount(place, h, BINS)]) for h in (up[1:], up[:-1])])
    elif case == "size only":  # 0 the price rises, 1 the next movement is large
        return case, np.stack([np.stack([np.bincount(place, minlength=BINS), np.bincount(place, h, BINS)]) for h in (up[1:], abs(d["ret"][1:]) > np.median(real()[1]))])
    elif case == "volatility 70":  # the state is set by the days before, so the rank is too
        t = np.arange(LONG, n - 1)
        place = np.array([min(int(np.mean(d["lvol"][i - LONG:i] < d["lvol"][i]) * BINS), BINS - 1) for i in t])
        return case, np.stack([np.bincount(place, minlength=BINS), np.bincount(place, up[1:][t], BINS)])[None]
    elif case == "vanished":  # by quarter: days on which yesterday's sentiment told the direction
        q = np.array([4 * (x.year - 2020) + (x.month - 1) // 3 for x in d["days"][1:]])
        hit = up[1:] == (d["high_sent"][:-1] > 0)
        return case, np.stack([np.bincount(q, minlength=20), np.bincount(q, hit, 20)])[None]
    else:
        group, hit = np.zeros(n - 1, int), up[1:]
    return case, np.stack([np.stack([np.bincount(place[group == g], minlength=BINS), np.bincount(place[group == g], hit[group == g], BINS)]) for g in range(group.max() + 1)])


if __name__ == "__main__":
    import engine as E
    total = {}
    with ProcessPoolExecutor(5) as ex:
        for c, v in ex.map(count, [(c, k) for c in CASES for k in DRAWS], chunksize=8):
            total[c] = total.get(c, 0) + v
    share = {c: (100 * v[:, 1] / v[:, 0]).round(2).tolist() for c, v in total.items()}
    (E.ROOT / "results/figures/ijies_cases_SYNTHETIC.json").write_text(json.dumps({"label": "SYNTHETIC, draws 1 to 40; share of rising days in %, by tenth of sentiment (volatility: by its rank among the 731 days before; size only: second row is the share of large movements; vanished: share of days on which the hint was right, by quarter)", "share": share}, indent=1), encoding="utf-8")
    print({c: np.round(v).tolist() for c, v in share.items()})

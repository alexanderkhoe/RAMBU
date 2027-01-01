"""Two covariates of Bitcoin, daily sentiment (`sent`, from tweets) and 30-day volatility (`lvol`, computed from the price), and eight features made from the same tweets and prices.
All are known at the close of the day. Terms: 05_methodology/rambu_covariate_plan.md, section 11."""
import csv
import datetime as dt

import numpy as np

import engine as E

SENT = ("sent", "sent_week", "sent_change", "disagreement", "strong", "tweets")
VOLA = ("lvol", "vol_week", "vol_change", "range")
NAMES = SENT + VOLA
_REAL = {}


def trailing(v, w, include=True):
    """Mean of the w days up to today (or up to yesterday); fewer days at the start, today itself on day 0."""
    return np.array([v[max(0, t - w + include):t + include].mean() if t + include > 0 else v[0] for t in range(len(v))])


def scores_by_day(days):
    """FinBERT scores of the distinct cleaned tweets of each day, as in engine.daily_sentiment."""
    tw, seen, out = E.load_tweets(), set(), {d: [] for d in days}
    with open(E.ROOT / "06_data/processed/tweet_scores.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            d = dt.date.fromisoformat(r["date"])
            key = (d, E.clean(tw[int(r["row"])]["full_text"]))
            if d in out and key not in seen:
                seen.add(key)
                out[d].append(float(r["finbert"]))
    return [np.array(out[d]) for d in days]


def bitcoin():
    if not _REAL:
        d = E.load_data(E.TEST_END)
        s, y = scores_by_day(d["days"]), E.load_yahoo(updated=True)
        a = y["date"].index(E.START)
        assert np.allclose([v.mean() for v in s], d["sent"])
        d["sent_week"], d["sent_change"] = trailing(d["sent"], 7), d["sent"] - trailing(d["sent"], 7, False)
        d["disagreement"], d["strong"], d["tweets"] = np.array([v.std() for v in s]), np.array([(abs(v) > .5).mean() for v in s]), np.log([len(v) for v in s])
        d["vol_week"] = np.log(E.rolling_std(E.log_returns(y["close"]), 7)[a:a + len(s)])
        d["vol_change"] = d["vol_week"] - d["lvol"]
        d["range"] = np.log(np.log(y["high"] / y["low"])[a:a + len(s)])
        assert all(np.isfinite(d[k]).all() and len(d[k]) == len(s) for k in NAMES)
        _REAL.update(d)
    return dict(_REAL)

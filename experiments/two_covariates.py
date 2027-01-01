"""SYNTHETIC: one price and two covariates, made like Bitcoin with daily sentiment and 30-day volatility. Plan: 05_methodology/rambu_covariate_plan.md, section 20.
Sizes of the daily moves are real and in their real order; the directions are made. Volatility is computed from the made price as on Bitcoin."""
import functools

import numpy as np
from scipy.stats import norm, rankdata

import engine as E
from covariate_library import BREAK, draw_places, side, step

HITS, WINDOW, LONG = (.55, .6, .65, .7, .8), 30, 731
CASES = {"none": ("none", .5)} | {f"{k} {int(100 * h)}": (k, h) for k in ("sentiment", "volatility", "both") for h in HITS} | \
    {"follows the price": ("echo", .8), "size only": ("size", .7), "sentiment 52": ("sentiment", .52), "vanished": ("vanished", .75), "already in the price": ("own", .7)}
EXTRA = {"extreme 60": ("extreme", .6), "extreme 70": ("extreme", .7), "unforeseen 70": ("bands", .7), "unforeseen 80": ("bands", .8)}  # EXP-039; kept apart so that the draws of CASES stay the same
SHAPES = {f"{n} {int(100 * h)}": (k, h) for n, k in (("two islands", "islands"), ("skewed wave", "wave"), ("local", "local"), ("extreme with volatility", "mixed")) for h in (.6, .7)}  # EXP-042, plan section 29; added last for the same reason

LINKED = {f"linked {r} {int(100 * h)}": ("linked", h) for r in (.5, .8) for h in (.6, .7)}  # EXP-044, plan section 30b: sentiment tells, volatility goes along with it (rank correlation .5 or .8); added last


@functools.lru_cache(1)
def real():
    d, y = E.load_data(E.TEST_END), E.load_yahoo(updated=True)
    a, r = y["date"].index(E.START), E.log_returns(y["close"])
    lead = LONG + WINDOW  # days before 2020, needed for the first volatility and its median
    return d["days"], abs(r[a - lead:a + len(d["days"])]), np.sort(d["sent"]), lead


def make(case, draw):
    """Data of one case; `high_vol` and `high_sent` are the states that set the direction (known to us, not to RAMBU)."""
    every = CASES | EXTRA | SHAPES | LINKED
    kind, hit = every[case]
    days, size, scores, lead = real()
    n, r = len(size), np.random.default_rng([6200, draw, list(every).index(case)])
    u, luck, coin = r.uniform(-1, 1, n), r.random(n), r.choice([-1., 1.], n)
    late = np.r_[np.zeros(lead, bool), [q >= BREAK for q in days]]
    if kind == "linked":
        first = np.r_[np.ones(WINDOW), [(coin * size)[t - WINDOW + 1:t + 1].std() for t in range(WINDOW, n)]]  # volatility does not depend much on the signs
        z, g = norm.ppf((rankdata(first) - .5) / n), 2 * np.sin(np.pi * float(case.split()[1]) / 6)
        u = 2 * norm.cdf(g * z + (1 - g * g) ** .5 * r.normal(size=n)) - 1
    ret, vol, high, lean = np.empty(n), np.full(n, np.nan), np.zeros(n), np.empty(n)
    for t in range(n):
        s = coin[t]  # direction of day t, set by what is known at the close of day t-1
        if t and kind == "own":
            told = side(ret[t - 1])
        elif t and kind in ("sentiment", "vanished", "linked"):
            told = side(u[t - 1])
        elif t and kind == "volatility":
            told = high[t - 1]
        elif t and kind == "both":
            told = high[t - 1] * side(u[t - 1])
        elif t and kind == "extreme":
            told = side(abs(u[t - 1]) - .5)
        elif t and kind == "bands":  # no correlation with u nor with |u|
            told = side(abs(abs(u[t - 1]) - .5) - .25)
        elif t and kind == "islands":
            x = (u[t - 1] + 1) / 2
            told = 1. if x < .21 or .45 <= x < .74 else -1.
        elif t and kind == "wave":
            told = side(np.sin(2 * np.pi * (.7 * (u[t - 1] + 1) + .3)))
        elif t and kind == "local":  # tells nothing on the other days
            told = side(u[t - 1] - .7) if u[t - 1] > .4 else 0
        elif t and kind == "mixed":
            told = high[t - 1] * side(abs(u[t - 1]) - .5)
        else:
            told = 0
        if told and not (kind == "vanished" and late[t]):
            s = told if luck[t] < hit else -told
        lean[t] = told
        ret[t] = s * size[t]
        if t >= WINDOW:
            vol[t] = ret[t - WINDOW + 1:t + 1].std(ddof=1)
        if t >= LONG + WINDOW - 1:
            high[t] = 1. if vol[t] > np.nanmedian(vol[t - LONG:t]) else -1.
    way = np.sign(ret) + (ret == 0)
    if kind == "echo":
        u = draw_places(way, step(hit), r)
    elif kind == "own":
        u = draw_places(way, step(.9), r)
    elif kind == "size":
        u = draw_places(np.r_[side(size[1:] - np.median(size)), 1.], step(hit), r)
    k = slice(lead, None)
    return {"days": days, "ret": ret[k], "sent": np.quantile(scores, (u[k] + 1) / 2), "lvol": np.log(vol[k]), "high_vol": high[k], "high_sent": side(u[k]), "told": lean[k]}

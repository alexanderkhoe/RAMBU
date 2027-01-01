"""Reads the stored SYNTHETIC series of data/synthetic. The same series can be made again from their seeds with two_covariates.make(case, draw).

The size of every daily move is the real one of Bitcoin; only the direction and the sentiment are made. A file therefore holds
the directions (one bit per day, including the 761 days before 2020 that the first volatility needs) and the sentiment."""
import functools

import numpy as np

import engine as E
import two_covariates as T

FOLDER = E.ROOT / "data/synthetic"


@functools.lru_cache(None)
def _file(name):
    z = np.load(FOLDER / f"SYNTHETIC_{name}.npz")
    return {k: z[k] for k in z.files}


def load(name, case, draw):
    """Series of one case and draw; name is testing, ablation, comparison, new_draws or no_hint. Same content as two_covariates.make (sentiment rounded to seven digits)."""
    z = _file(name)
    i = int(np.flatnonzero((z["case"] == case) & (z["draw"] == draw))[0])
    days, size, _, lead = T.real()
    ret = np.where(np.unpackbits(z["direction_bits"][i])[:len(size)] == 1, 1., -1.) * size
    return {"days": days, "ret": ret[lead:], "sent": z["sentiment"][i].astype(float), "lvol": np.log(E.rolling_std(ret, T.WINDOW))[lead:]}


def draws(name):
    """All (case, draw) pairs of a file."""
    z = _file(name)
    return list(zip(z["case"].tolist(), z["draw"].tolist()))

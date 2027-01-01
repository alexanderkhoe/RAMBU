# Copyright (c) 2027 Alexander Agung Santoso Gunawan and Michael
# SPDX-License-Identifier: AGPL-3.0-only
"""RAMBU (version 5): can a covariate help a machine learning model beat the random walk?

RAMBU does not forecast. It looks at the daily returns and at two covariates of a training period, and answers
  1. which covariates, if any, tell something about the direction of the next day,
  2. how strong that hint is,
  3. which groups of models are worth trying. If no covariate helps, it advises the random walk.

Needs NumPy and SciPy only. `assess` is the same calculation as experiments/rambu_v5.py, which made the results of the
paper; tests/test_release.py checks that both give the same answer.

    from rambu import assess, advise
    result = assess(returns, {"sentiment": s, "volatility": v})
    print(advise(result))

Value t of a covariate must be known at the close of day t.
"""
import numpy as np
from scipy.stats import chi2, norm

ALPHA = .05   # level of all tests; shared equally by the five questions
WAVES = 4     # cosine waves that describe the shape of a link
DAYS = 5      # past days that are looked at
LIMITS = {"linear": .01, "trees": .02, "recurrent and attention": .04, "dense": .24}  # lowest strength per model group, learned on synthetic draws 1 to 10


def rank(X):
    """Ranks of each row, spread evenly between -0.5 and 0.5."""
    X = np.atleast_2d(X)
    return (X.argsort(1).argsort(1) + .5) / X.shape[1] - .5


def past(X):
    """Values 1 to DAYS days before, one block of columns per row of X."""
    n = X.shape[1]
    return np.column_stack([c[DAYS - k:n - k] for c in X for k in range(1, DAYS + 1)])


def past_of_price(returns):
    """Orthonormal columns with everything the price itself has shown: ranked returns, their sizes, products of two sizes, and directions."""
    direction, moves = np.sign(returns), rank(returns)[0]
    size = rank(abs(returns))[0]
    pair = size * np.r_[0, size[:-1]]
    return np.linalg.qr(np.column_stack([np.ones(len(returns) - DAYS), past(np.stack([moves, size, pair, direction]))]))[0]


def waves(c, day):
    """The covariate `day` days before, as cosine waves of its rank: high or low, middle or extreme, and two finer shapes."""
    u = rank(c)[0][DAYS - day:len(c) - day] + .5
    return np.cos(np.pi * np.outer(u, np.arange(1, WAVES + 1)))


def clean(X, Q):
    """Orthonormal columns of X after taking out what Q already holds."""
    U, s, _ = np.linalg.svd(X - Q @ (Q.T @ X), full_matrices=False)
    return U[:, s > 1e-8 * s[0]]


def change(e, g):
    """Day after which the hint g is gone, or None while it holds (Kolmogorov limit for the largest drop of the running sum)."""
    x, n = g * e, len(e)
    b = np.cumsum(x - x.mean()) / (x.std() * n ** .5)
    t = int(np.argmax(b)) + 1
    if t >= n or np.exp(-2 * b[t - 1] ** 2) >= ALPHA:
        return None
    return None if g[t:] @ e[t:] / np.linalg.norm(g[t:]) >= norm.isf(ALPHA) else t


def assess(returns, covariates):
    """Assess two covariates on a training period. Returns the advised covariates, the total strength and the answer to every question."""
    returns = np.asarray(returns, float)
    covariates = {k: np.asarray(c, float) for k, c in covariates.items()}
    if len(covariates) != 2:
        raise ValueError("RAMBU takes exactly two covariates")
    if any(len(c) != len(returns) for c in covariates.values()) or not all(np.isfinite(v).all() for v in (returns, *covariates.values())):
        raise ValueError("returns and covariates must have the same length and no missing values")

    # Step 1, Granger's idea: take out of the direction whatever the past of the price already tells
    direction, Q = np.sign(returns), past_of_price(returns)
    e = direction[DAYS:] - Q @ (Q.T @ direction[DAYS:])

    # Step 2, the idea of entropy: questions that do not depend on one shape of the link
    questions = {(k, "yesterday"): waves(c, 1) for k, c in covariates.items()}
    questions |= {(k, "days before"): np.column_stack([waves(c, d) for d in range(2, DAYS + 1)]) for k, c in covariates.items()}
    a, b = (questions[k, "yesterday"] for k in covariates)
    both = {("both", "yesterday"): np.column_stack([a[:, i] * b[:, j] for i in range(WAVES) for j in range(WAVES) if (i + 1) * (j + 1) <= WAVES])}

    limit, advised, strength, report = ALPHA / (len(questions) + 1), set(), 0., {}
    while questions or both:
        # Step 3, the spectral idea: explained share, its probability, and the share beyond chance (strength)
        T = {}
        for q, F in (questions or both).items():
            U = clean(F, Q)
            s = U.T @ e
            share = float(s @ s / (e @ e))
            T[q] = float(chi2.sf((len(e) - Q.shape[1]) * share, U.shape[1])), max(0., share - U.shape[1] / len(e)), U @ s
        q = min(T, key=lambda k: T[k][0])
        p, power, g = T[q]
        if p >= limit:
            report |= {k: {"p": t[0], "strength": t[1], "verdict": "no hint", "gone_after_day": None} for k, t in T.items()}
            both = both if questions else {}
            questions = {}
            continue
        # Step 4: does the hint still hold at the end of the period?
        t = change(e, g)
        report[q] = {"p": p, "strength": power, "verdict": "holds" if t is None else "gone", "gone_after_day": t}
        if t is None:
            advised, strength = advised | (set(covariates) if q[0] == "both" else {q[0]}), strength + power
        if not questions:
            break
        # Step 5: take the covariate just judged out as well, so that a look-alike is not counted twice
        F = questions[q]
        U = clean(F if t is None else np.column_stack([F, F * (np.arange(len(e)) >= t)[:, None]]), Q)
        Q, e = np.column_stack([Q, U]), e - U @ (U.T @ e)
        questions = {k: F for k, F in questions.items() if k[0] != q[0]}
    return {"advised": sorted(advised), "strength": strength, "report": report}


def advise(result):
    """Step 6: covariates and model groups worth trying, or the random walk."""
    groups = [g for g, low in LIMITS.items() if result["advised"] and result["strength"] > low]
    return {"covariates": result["advised"] if groups else [], "model groups": groups or ["random walk"], "strength": result["strength"]}

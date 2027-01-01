"""Pilot, exploratory: the spectral predictability of arXiv 2511.08884 against a modified version, on stored SYNTHETIC series (T6) and Bitcoin. No model is trained.

Original: omega = 1 - spectral entropy / log K of the series itself.
Modified: for each channel c built from days before t (own past, own size, product of two sizes, a covariate) the one-sided cross-spectrum
G_c(f) = |sum_k rho_c(k) exp(-i 2 pi f k)|^2, k = 1..L. Its mean over f is sum_k rho_c(k)^2 (Parseval), the share of the target that the channel foretells linearly.
Each value is compared with random references: random directions with the real sizes (own channels), circular shifts (covariates).
Draws 1 to 20 are those of EXP-022; draw 0 served its tuning and is not used.
Usage: spectral_pilot.py part <i> <n>, for each i below n; then analyse_spectral_pilot.py"""
import json
import sys

import numpy as np

import engine as E
from matched import FORMS, N, TEST, make
from stats import holm

L, B, HITS = 5, 499, (.5, .525, .55, .6, .65, .7, .8, .9)
OUT = E.ROOT / "results/spectral_pilot.json"
CHANNELS = ("own", "size", "pair")


def omega(X):
    """Original measure, one series per row."""
    X = np.atleast_2d(X)
    P = abs(np.fft.rfft((X - X.mean(1, keepdims=True)) * np.hanning(X.shape[1]), axis=1)[:, 1:]) ** 2
    p = P / P.sum(1, keepdims=True)
    return 1 + (p * np.log(np.where(p > 0, p, 1))).sum(1) / np.log(p.shape[1])


def rank(X):
    X = np.atleast_2d(X)
    return (X.argsort(1).argsort(1) + .5) / X.shape[1] - .5


def unit(X):
    X = X - X.mean(1, keepdims=True)
    return X / np.sqrt((X ** 2).sum(1, keepdims=True))


def power(C, Y):
    """Mean over frequency of the one-sided cross-spectrum of channel C and target Y."""
    n, rho = Y.shape[1], []
    for k in range(1, L + 1):
        a, b = np.broadcast_arrays(unit(C[:, :n - k]), unit(Y[:, k:]))
        rho.append((a * b).sum(1))
    return (np.array(rho) ** 2).sum(0)


def channels(X):
    u = rank(abs(X))
    return {"own": rank(X), "size": u, "pair": u * np.c_[np.zeros(len(u)), u[:, :-1]]}


def p_up(v, s):
    return float((1 + (s >= v).sum()) / (len(s) + 1))


def profile(x, r, covariates=None):
    """Direction of tomorrow: excess power and p per channel."""
    S = abs(x) * r.choice([-1., 1.], (B, len(x)))
    c0, cs, y0, ys, out = channels(x), channels(S), np.sign(x)[None], np.sign(S), {}
    for c in CHANNELS:
        v, s = power(c0[c], y0)[0], power(cs[c], ys)
        out[c] = {"excess": float(v - s.mean()), "p": p_up(v, s)}
    for name, c in (covariates or {}).items():
        # what the own channels already foretell is taken out of the target first
        Z = np.column_stack([np.ones(len(x) - L)] + [c0[q][0, L - k:len(x) - k] for q in CHANNELS for k in range(1, L + 1)])
        t = y0[0, L:]
        t = np.r_[np.zeros(L), t - Z @ np.linalg.lstsq(Z, t, rcond=None)[0]][None]
        C = np.stack([np.roll(c, k) for k in np.r_[0, r.integers(60, len(c) - 60, B)]])
        v = power(rank(C), t)
        out[name] = {"excess": float(v[0] - v[1:].mean()), "p": p_up(v[0], v[1:])}
    for c, q in zip(out, holm([a["p"] for a in out.values()])):
        out[c]["p_holm"] = float(q)
    found = [c for c in out if out[c]["p_holm"] < .05]
    o, os_ = omega(x)[0], omega(S)
    return {"channels": out, "label": min(found, key=lambda c: (out[c]["p"], -out[c]["excess"])) if found else "none", "omega": float(o), "omega_p": p_up(o, os_)}


def unseen(form, hit, r):
    """Rules that the channels were not built for. Sizes are those of Bitcoin."""
    size = abs(make("real", .5, 0)["ret"])
    right, s, u = r.random(len(size)) < hit, r.choice([-1., 1.], len(size)), rank(size)[0]
    for t in range(3, len(size)):
        g = {"weekly": 1. if t % 7 < 3 else -1., "last three days": np.sign(s[t - 1] + s[t - 2] + s[t - 3]), "agreement of two directions": s[t - 1] * s[t - 2],
             "mixed": s[t - 1] if u[t - 1] > 0 else 1.}[form]
        s[t] = g if right[t] else -g
    return size * s


def cases():
    out = [(f, h, d) for f in FORMS for h in HITS for d in range(1, 21)]
    return out + [("new:" + f, h, d) for f in ("weekly", "last three days", "agreement of two directions", "mixed") for h in (.5, .6, .7, .8) for d in range(20)] + [("cov", h, d) for h in (0., .02, .05, .1) for d in range(40)]


def run(case):
    form, hit, draw = case
    r = np.random.default_rng([77, draw, int(1000 * hit), sum(map(ord, form))])
    if form == "cov":  # covariate that explains a share of tomorrow's direction, and has a persistence of its own
        x = make("linear", .5, draw)["ret"][:N]
        n = r.normal(size=N)
        for t in range(1, N):
            n[t] = .7 * n[t - 1] + .51 ** .5 * n[t]
        return profile(x, r, {"covariate": hit ** .5 * np.r_[np.sign(x[1:]), 0] + (1 - hit) ** .5 * n})
    return profile((unseen(form[4:], hit, r) if form[:4] == "new:" else make(form, hit, draw)["ret"])[:N], r)


if __name__ == "__main__":
    # checks by hand: a pure wave is nearly 1, noise is near 0; the mean of the cross-spectrum equals the sum of squared correlations
    t = np.arange(512)
    assert omega(np.sin(2 * np.pi * t / 16))[0] > .8 and omega(np.random.default_rng(1).normal(size=512))[0] < .15
    q = np.random.default_rng(2).normal(size=(1, 60)); w = np.r_[0, q[0, :-1]][None]
    g = [(unit(q[:, :60 - k]) * unit(w[:, k:])).sum() for k in range(1, L + 1)]
    f = np.arange(64) / 64
    assert abs(np.mean(abs(sum(a * np.exp(-2j * np.pi * f * k) for k, a in enumerate(g, 1))) ** 2) - power(q, w)[0]) < 1e-12 and abs(g[0] - 1) < 1e-12
    i, n = int(sys.argv[2]), int(sys.argv[3])
    part = E.ROOT / f"results/_spectral_{i}.json"
    part.write_text(json.dumps([[*c, run(c)] for c in cases()[i::n]]), encoding="utf-8")

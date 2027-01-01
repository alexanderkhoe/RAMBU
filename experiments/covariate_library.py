"""SYNTHETIC covariates and features whose five properties are known, to test RAMBU. Plan: 05_methodology/rambu_covariate_plan.md, sections 9 and 11.
Covariate: a source of information of its own. Feature: a form computed from a covariate or from the price; here `twin` and `momentum` only.
They are drawn AFTER the direction of the price they foretell, so they hold knowledge of the future by design: for testing a method, never for a real forecast.

A covariate value has a place u between -1 (lowest) and 1 (highest). Given the later direction y (+1, -1), u is drawn with density proportional to 1 + y g(u), where g is the lean:
the chance of a rise after a value at u is (1 + g(u)) / 2 when rises and falls are equally frequent. The places are then mapped on the real values of sentiment (fast) or 30-day volatility (slow).

Three price series: A Bitcoin itself; B real sizes, a day repeats the direction of the day before with 70%; C real sizes, the direction follows a slow state with 70%.
Usage: covariate_library.py [catalogue]  (writes 06_data/synthetic/rambu_covariates/; with `catalogue` the daily files are left alone)"""
import csv
import datetime as dt
import json
import sys

import numpy as np

import engine as E
from candidates import bitcoin

DRAWS, BREAK = range(0, 21), dt.date(2022, 7, 1)
OUT = E.ROOT / "06_data/synthetic/rambu_covariates"
side = lambda u: np.where(u > 0, 1., -1.)
step = lambda h: lambda u: (2 * h - 1) * side(u)
smooth = lambda h: lambda u: 2 * (2 * h - 1) * u
extreme = lambda h: lambda u: (2 * h - 1) * side(u) * (abs(u) > .6)
curved = lambda h: lambda u: (2 * h - 1) * side(abs(u) - .5)

# name: (price series, kind, five properties, right answer, meaning). Properties: 1 leads, 2 direction, 3 often enough, 4 lasts, 5 adds. y yes, n no, w weak, - not applicable
CATALOGUE = {
    "strong": ("A", "fast", "yyyyy", "keep", "Nilai tinggi diikuti kenaikan, benar 70%"),
    "medium": ("A", "fast", "yyyyy", "keep", "Seperti strong, benar 65%"),
    "gradual": ("A", "fast", "yyyyy", "keep", "Makin tinggi nilainya, makin besar peluang naik; rata-rata benar 65%"),
    "extreme_only": ("A", "fast", "yyyyy", "keep", "Hanya seperlima nilai tertinggi dan terendah yang berbicara, benar 80% pada hari itu"),
    "curved": ("A", "fast", "yyyyy", "keep", "Nilai sangat tinggi maupun sangat rendah diikuti kenaikan, nilai tengah diikuti penurunan; benar 70%"),
    "delayed": ("A", "fast", "yyyyy", "keep", "Berpengaruh tiga hari kemudian, benar 70%"),
    "gated_signal": ("A", "fast", "yyyyy", "keep with state_gate", "Benar 80%, tetapi hanya ketika state_gate tinggi"),
    "state_gate": ("A", "slow", "yyyyy", "keep with gated_signal", "Keadaan yang berubah pelan; tidak menunjuk arah, memberi tahu kapan gated_signal berlaku"),
    "flip_signal": ("A", "fast", "yyyyy", "keep with state_flip", "Benar 70% bila dibaca bersama state_flip; sendirian tidak berguna"),
    "state_flip": ("A", "slow", "yyyyy", "keep with flip_signal", "Keadaan yang berubah pelan; saat tinggi flip_signal diikuti, saat rendah dibalik"),
    "emerging": ("A", "fast", "yyyyy", "drop at first, keep later", "Tidak berguna sampai Juni 2022, lalu benar 70%"),
    "echo": ("A", "fast", "n----", "drop: follows the price", "Mengikuti gerakan hari yang sama (80%), tidak memberi tahu besok"),
    "noise_fast": ("A", "fast", "n----", "drop: no link", "Acak, berubah cepat seperti sentimen"),
    "noise_slow": ("A", "slow", "n----", "drop: no link", "Acak, berubah pelan seperti volatilitas"),
    "size_only": ("A", "fast", "yn---", "drop: size, not direction", "Menunjuk besar gerakan besok (70%), bukan arahnya"),
    "weak": ("A", "fast", "yynyy", "drop: too weak", "Benar 52%"),
    "borderline": ("A", "fast", "yywyy", "either; report as weak", "Benar 55%"),
    "vanished": ("A", "fast", "yyyny", "keep at first, drop later", "Benar 75% sampai Juni 2022, lalu tidak berguna"),
    "fading": ("A", "fast", "yyyny", "keep at first, drop later", "Benar 80% pada awal 2020, turun lurus menjadi 50% pada akhir 2024"),
    "reversed": ("A", "fast", "yyyny", "keep at first, never trust the old rule later", "Benar 70% sampai Juni 2022, lalu berbalik: nilai tinggi diikuti penurunan"),
    "twin": ("A", "fast", "yyyyn", "drop if strong is kept", "Kembaran strong dengan sedikit derau"),
    "momentum": ("B", "fast", "yyyyn", "drop: already in the price", "Mengulang arah hari ini (90%); berguna, tetapi harga sendiri sudah memuatnya"),
    "news": ("B", "fast", "yyyyy", "keep", "Benar 70% dan tidak termuat dalam harga"),
    "slow_driver": ("C", "slow", "yyyyw", "keep; partly in the price", "Keadaan yang berubah pelan dan menentukan arah (70%); sebagian terbaca dari harga"),
}

# what each series is computed from; all others are covariates, sources of their own
FEATURE_OF = {"twin": "strong", "momentum": "price B"}
# the form in which a useful covariate shows its hint; all others: its level on the day before
SHOWN_BY = {"extreme_only": "level; clearer with outer fifths", "curved": "distance from the middle", "delayed": "level three days before", "gated_signal": "level x state_gate", "state_gate": "level x gated_signal",
            "flip_signal": "level x state_flip", "state_flip": "level x flip_signal"} | {k: "none" for k in ("echo", "noise_fast", "noise_slow", "size_only")}


def draw_places(y, g, r):
    """Places u with density proportional to 1 + y g(u), one per day. `g` maps an array of places (one per day) to leans."""
    u, todo = np.empty(len(y)), np.arange(len(y))
    while len(todo):
        v = r.uniform(-1, 1, len(y))
        ok = r.random(len(y)) * 2 < 1 + y * g(v)
        u[todo[ok[todo]]] = v[todo[ok[todo]]]
        todo = todo[~ok[todo]]
    return u


def slow_places(n, r, phi=.98):
    z = r.normal(size=n)
    for t in range(1, n):
        z[t] = phi * z[t - 1] + (1 - phi ** 2) ** .5 * z[t]
    return 2 * (z.argsort().argsort() + .5) / n - 1


def library(draw):
    """Prices A, B, C (log returns), covariate values, places, and the lean in force on each day (1: as designed)."""
    d, r = bitcoin(), np.random.default_rng([5100, draw])
    n, size = len(d["ret"]), abs(d["ret"])
    late = np.array([q >= BREAK for q in d["days"]])
    ahead = lambda s, k: np.r_[s[k:], r.choice([-1., 1.], k)]  # the days after the end are unknown: random
    A, u = np.sign(d["ret"]), {}
    y1, act = ahead(A, 1), np.ones(n)
    for k, g in (("strong", step(.7)), ("medium", step(.65)), ("gradual", smooth(.65)), ("extreme_only", extreme(.8)), ("curved", curved(.7)), ("weak", step(.52)), ("borderline", step(.55))):
        u[k] = draw_places(y1, g, r)
    u["delayed"] = draw_places(ahead(A, 3), step(.7), r)
    u["state_gate"], u["state_flip"], u["noise_slow"] = (slow_places(n, r) for _ in range(3))
    fade, flip = np.linspace(1, 0, n), np.where(late, -1., 1.)
    for k, h, on in (("gated_signal", .8, 1. * (u["state_gate"] > 0)), ("flip_signal", .7, side(u["state_flip"])), ("emerging", .7, 1. * late), ("vanished", .75, 1. * ~late), ("fading", .8, fade), ("reversed", .7, flip)):
        u[k] = draw_places(y1, lambda v, h=h, on=on: on * step(h)(v), r)
    u["echo"], u["noise_fast"] = draw_places(A, step(.8), r), r.uniform(-1, 1, n)
    u["size_only"] = draw_places(np.r_[side(size[1:] - np.median(size)), 1.], step(.7), r)
    w = u["strong"] + r.normal(0, .3, n)
    u["twin"] = 2 * (w.argsort().argsort() + .5) / n - 1
    B, C, state = np.ones(n), np.ones(n), slow_places(n, r)
    qb, qc = r.random(n), r.random(n)
    for t in range(1, n):
        B[t] = B[t - 1] if qb[t] < .7 else -B[t - 1]
        C[t] = side(state[t - 1]) if qc[t] < .7 else -side(state[t - 1])
    u["momentum"], u["news"], u["slow_driver"] = draw_places(B, step(.9), r), draw_places(ahead(B, 1), step(.7), r), state
    real = {"fast": np.sort(d["sent"]), "slow": np.sort(d["lvol"])}
    X = {k: np.quantile(real[CATALOGUE[k][1]], (u[k] + 1) / 2) for k in CATALOGUE}
    return {"days": d["days"], "A": d["ret"], "B": size * B, "C": size * C}, X, u


def rule(k, u):
    """Forecast direction of tomorrow by the rule as designed at the start (known to us, not to RAMBU); 0 where the covariate is silent."""
    v = u[k]
    if k in ("gated_signal", "state_gate"):
        return side(u["gated_signal"]) * (u["state_gate"] > 0)
    if k in ("flip_signal", "state_flip"):
        return side(u["flip_signal"]) * side(u["state_flip"])
    return {"extreme_only": side(v) * (abs(v) > .6), "curved": side(abs(v) - .5), "delayed": np.r_[0, 0, side(v)[:-2]]}.get(k, side(v))


def measured(draw):
    """What the finished data show, per covariate."""
    P, X, u = library(draw)
    old, out = np.array([q < BREAK for q in P["days"]])[1:], {}
    rk = lambda v: v.argsort().argsort()
    for k, (p, *_) in CATALOGUE.items():
        y, f, z = np.sign(P[p]), rule(k, u)[:-1], np.abs(P[p])
        hit = lambda m: float(100 * np.mean((f == y[1:])[m & (f != 0)]))
        out[k] = {"right_pct": hit(old | ~old), "right_before_pct": hit(old), "right_after_pct": hit(~old), "speaks_pct": float(100 * np.mean(f != 0)),
                  "alone_right_pct": float(100 * np.mean(side(u[k])[:-1] == y[1:])), "same_day_right_pct": float(100 * np.mean(side(u[k]) == y)),
                  "with_size_of_tomorrow": float(np.corrcoef(rk(u[k][:-1]), rk(z[1:]))[0, 1]), "memory": float(np.corrcoef(rk(u[k][:-1]), rk(u[k][1:]))[0, 1]), "with_strong": float(np.corrcoef(rk(u[k]), rk(u["strong"]))[0, 1])}
    return out


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for i in () if "catalogue" in sys.argv else DRAWS:
        P, X, _ = library(i)
        with open(OUT / f"SYNTHETIC_draw_{i:02d}.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["date", "return_A_bitcoin", "return_B_synthetic", "return_C_synthetic", *X])
            w.writerows([[d, *(f"{v:.8f}" for v in row)] for d, *row in zip(P["days"], P["A"], P["B"], P["C"], *X.values())])
    M = [measured(i) for i in DRAWS if i]
    mean = {k: {q: float(np.mean([m[k][q] for m in M])) for q in M[0][k]} for k in CATALOGUE}
    with open(OUT / "catalogue.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "level", "computed_from", "shown_by_feature", "price_series", "kind", "p1_leads", "p2_direction", "p3_often", "p4_lasts", "p5_adds", "right_answer", "keterangan", *mean["strong"]])
        for k, (p, kind, five, answer, text) in CATALOGUE.items():
            w.writerow([k, "feature" if k in FEATURE_OF else "covariate", FEATURE_OF.get(k, "own source"), SHOWN_BY.get(k, "level the day before"), p, kind, *({"y": "yes", "n": "no", "w": "weak", "-": "not applicable"}[c] for c in five), answer, text, *(round(v, 3) for v in mean[k].values())])
    (OUT / "measured_by_draw.json").write_text(json.dumps({"label": "SYNTHETIC covariates", "draws": list(DRAWS)[1:], "measured": M}), encoding="utf-8")
    for k, m in mean.items():
        print(f"{k:13s}", " ".join(f"{q[:12]}={v:6.2f}" for q, v in m.items()))

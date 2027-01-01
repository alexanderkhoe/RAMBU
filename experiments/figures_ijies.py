"""Figures of the IJIES manuscript (greyscale, no letters inside the images), all from stored results. Output: results/figures/ijies_fig*.png"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Rectangle

import engine as E

plt.rcParams.update({"font.family": "Times New Roman", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .7, "savefig.dpi": 300})
OUT, RES = E.ROOT / "results/figures", E.ROOT / "results"
load = lambda n: json.loads((RES / n).read_text(encoding="utf-8"))


def series():
    d, y = E.load_data(E.TEST_END), E.load_yahoo(updated=True)
    days = np.array(d["days"], "datetime64[D]")
    at = {q: i for i, q in enumerate(y["date"])}
    close = np.array([y["close"][at[q]] for q in d["days"]])
    s = np.asarray(d["sent"], float)
    fig, ax = plt.subplots(4, 1, figsize=(6.5, 3.9), sharex=True)
    ax[0].semilogy(days, close, "k", lw=.8)
    ax[0].set_yticks([1e4, 3e4, 1e5], ["10,000", "30,000", "100,000"])
    ax[0].minorticks_off()
    ax[1].plot(days, 100 * np.asarray(d["ret"]), "k", lw=.4)
    ax[1].set_ylim(-20, 20)  # one day lies outside; said in the caption
    ax[2].plot(days, s, color=".7", lw=.4)
    ax[2].plot(days[29:], np.convolve(s, np.ones(30) / 30, "valid"), "k", lw=1)
    ax[3].plot(days, 100 * np.exp(np.asarray(d["lvol"])), "k", lw=.8)
    for a, t in zip(ax, ("Price (USD)", "Return (%)", "Sentiment", "Volatility (%)")):
        a.set_ylabel(t)
    fig.align_ylabels()
    fig.tight_layout(h_pad=.5)
    fig.savefig(OUT / "ijies_fig1_bitcoin.png")
    print("return range", 100 * min(d["ret"]), 100 * max(d["ret"]), len(days))


def flow():
    fig, ax = plt.subplots(figsize=(6.6, 2.6))
    ax.set_xlim(0, 100), ax.set_ylim(2, 43), ax.axis("off")

    def box(x, y, w, h, t, fill="white", bold=False):
        ax.add_patch(Rectangle((x, y), w, h, fc=fill, ec="k", lw=.8))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=9, weight="bold" if bold else None, linespacing=1.15)

    def arrow(a, b, t=None, dx=0, dy=1.2):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=9, lw=.8, color="k", shrinkA=0, shrinkB=0))
        if t:
            ax.text((a[0] + b[0]) / 2 + dx, (a[1] + b[1]) / 2 + dy, t, ha="center", fontsize=9, style="italic")
    box(0, 26, 17, 13, "Price and\ntwo covariates", ".92")
    box(22, 26, 17, 13, "Take out the\npast of the price")
    box(44, 26, 16, 13, "Is there\na hint?")
    box(65, 26, 15, 13, "Does it\nstill hold?")
    box(85, 26, 15, 13, "Measure its\nstrength")
    box(78, 3, 22, 13, "Advise covariate\nand model group", ".8", True)
    box(41, 3, 22, 13, "Advise the\nrandom walk", ".8", True)
    for a, b in ((17, 22), (39, 44)):
        arrow((a, 32.5), (b, 32.5))
    arrow((60, 32.5), (65, 32.5), "yes")
    arrow((80, 32.5), (85, 32.5), "yes")
    arrow((52, 26), (52, 16), "no", 2.6, -.5)
    arrow((68, 26), (59, 16), "no", -2.6, .8)
    arrow((92.5, 26), (92.5, 16))
    arrow((87, 26), (63, 12), "too weak", 8, -1)
    for x, t in ((30.5, "Granger"), (52, "Entropy"), (92.5, "Spectral")):
        ax.text(x, 40, t, ha="center", fontsize=9, color=".3")
    fig.subplots_adjust(0.005, 0.01, .995, .99)
    fig.savefig(OUT / "ijies_fig2_rambu.png")


def groups():
    g = load("rambu_v5.json")["groups"]
    names = {"linear": "Linear", "trees": "Trees", "recurrent and attention": "Recurrent and\nattention", "dense": "Dense"}
    fig, ax = plt.subplots(figsize=(5.6, 2.5))
    for k, (key, mark, fill, lab) in enumerate((("above the limit", "o", "k", "Strength above the limit of the group"), ("without advice", "s", "white", "No covariate advised"))):
        for i, q in enumerate(names):
            m, lo, hi = g[key][q]
            ax.errorbar(m, 3 - i + .13 - .26 * k, xerr=[[m - lo], [hi - m]], fmt=mark, color="k", mfc=fill, ms=5, lw=1, capsize=2, label=lab if i == 0 else None)
    ax.axvline(0, color=".5", lw=.8, ls="--")
    ax.text(0, 3.55, "random walk", ha="center", va="bottom", fontsize=9, color=".3")
    ax.set_yticks([3, 2, 1, 0], names.values())
    ax.set_ylim(-.5, 3.5)
    ax.set_xlabel("Gain in absolute error over the random walk (%)")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(.45, 1.1), ncol=2, fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "ijies_fig3_groups_SYNTHETIC.png")


def seen():
    P = load("rambu_v5_bitcoin.json")["planted_SYNTHETIC"]
    fig, ax = plt.subplots(figsize=(5.2, 2.6))
    for name, lab, mark in (("sent", "Sentiment", "o"), ("lvol", "Volatility", "s")):
        for long in (False, True):
            X = sorted({p["share"] for p in P})
            y = [np.mean([p["found"] for p in P if p["covariate"] == name and p["share"] == x and (p["window"] == "2020-2024") == long]) for x in X]
            ax.plot([100 * x for x in X], y, color="k" if not long else ".55", ls="-" if name == "sent" else "--", marker=mark, mfc="white" if name == "lvol" else None, ms=4, lw=1, label=f"{lab}, {'five' if long else 'two'} years")
    ax.set_xlabel("Days on which the planted hint is right (%)")
    ax.set_ylabel("Hint found (%)")
    ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1, 1))
    fig.tight_layout()
    fig.savefig(OUT / "ijies_fig4_seen_SYNTHETIC.png")


if __name__ == "__main__":
    series(), flow(), groups(), seen()

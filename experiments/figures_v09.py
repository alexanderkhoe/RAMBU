"""New figures of draft 9 (greyscale), from stored results only: RAMBU step by step, what makes the cases hard, and from advice to forecast. Output: results/figures/v09_*.png"""
import json

import numpy as np

import figures_ijies as F
from figures_ijies import FancyArrowPatch, Rectangle, plt


def flow():
    fig, ax = plt.subplots(figsize=(6.6, 2.75))
    ax.set_xlim(0, 100), ax.set_ylim(0, 46), ax.axis("off")

    def box(x, y, w, h, t, fill="white", bold=False):
        ax.add_patch(Rectangle((x, y), w, h, fc=fill, ec="k", lw=.8))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=9, weight="bold" if bold else None, linespacing=1.15)

    def path(*p, t=None, at=(0, 0)):
        for a, b in zip(p[:-2], p[1:-1]):
            ax.plot(*zip(a, b), color="k", lw=.8, solid_capstyle="butt")
        ax.add_patch(FancyArrowPatch(p[-2], p[-1], arrowstyle="-|>", mutation_scale=9, lw=.8, color="k", shrinkA=0, shrinkB=0))
        if t:
            ax.text(*at, t, ha="center", va="center", fontsize=9, style="italic")
    box(0, 22, 15, 13, "Price and\ntwo covariates", ".92")
    box(19, 22, 17, 13, "Remove the past\nof the price")
    box(41, 22, 17, 13, "Clearest hint\namong the open\nquestions")
    box(65, 22, 14, 13, "Does it\nstill hold?")
    box(85, 22, 15, 13, "Accept it, add\nits strength")
    box(37, 2, 25, 11, "Both together?\n(asked once, at the end)")
    box(0, 2, 27, 11, "Advise the random walk", ".8", True)
    box(74, 2, 26, 11, "Advise covariate and\nsuitable models", ".8", True)
    path((15, 28.5), (19, 28.5))
    path((36, 28.5), (41, 28.5))
    path((58, 28.5), (65, 28.5), t="found", at=(61.5, 30.6))
    path((79, 28.5), (85, 28.5), t="yes", at=(82, 30.6))
    path((72, 35), (72, 42), (49.5, 42), (49.5, 35), t="no", at=(74, 38))
    path((92.5, 35), (92.5, 42), (49.5, 42), (49.5, 35))
    ax.text(70, 44.2, "remove what was judged, ask the remaining questions again", ha="center", va="center", fontsize=9, style="italic")
    path((49.5, 22), (49.5, 13), t="none", at=(53, 17.5))
    path((37, 7.5), (27, 7.5), t="nothing\naccepted", at=(32, 12))
    path((62, 7.5), (74, 7.5), t="something\naccepted", at=(68, 12))
    fig.subplots_adjust(.005, .01, .995, .99)
    fig.savefig(F.OUT / "v09_rambu.png")


def cases():
    share = {c: np.array(v) for c, v in json.loads((F.OUT / "ijies_cases_SYNTHETIC.json").read_text(encoding="utf-8"))["share"].items()}
    P = [("none", "SC01", "no hint"), ("sentiment 70", "SC02–SC05", "sentiment"), ("volatility 70", "SC06–SC09", "volatility"), ("both 70", "SC10–SC13", "only both together"), ("extreme 70", "SC14–SC15", "extreme sentiment"),
         ("unforeseen 70", "SC16–SC17", "alternating ranges"), ("sentiment 52", "SC18", "trap: far too weak"), ("follows the price", "SC19", "trap: follows the price"), ("size only", "SC20", "trap: tells the size"), ("already in the price", "SC21", "trap: repeats the price"),
         ("vanished", "SC22", "vanished hint"), ("two islands 70", "SC23–SC24", "two islands"), ("skewed wave 70", "SC25–SC26", "skewed wave"), ("local 70", "SC27–SC28", "highest values only"), ("extreme with volatility 70", "SC29–SC30", "extreme + volatility")]
    words = {"both 70": ("low volatility", "high volatility"), "extreme with volatility 70": ("low volatility", "high volatility"), "already in the price": ("price fell", "price rose"), "follows the price": ("rises next day", "rose same day"), "size only": ("price rises", "large movement")}
    first = ("follows the price", "size only")  # the filled line is the next direction, in every panel
    fig, axes = plt.subplots(3, 5, figsize=(6.9, 3.6), sharey=True)
    x = (np.arange(10) + .5) * 10
    solid, open_ = dict(color="k", lw=1.1, marker="o", ms=2.8), dict(color=".5", lw=1.1, ls="--", marker="o", ms=2.8, mfc="white")
    for i, (a, (c, no, name)) in enumerate(zip(axes.flat, P)):
        a.axhline(50, color=".7", lw=.7)
        s = share[c]
        if c == "vanished":
            a.plot(np.arange(20) / 4 + 2020.125, s[0], **solid)
            a.set_xlim(2020, 2025), a.set_xticks([2020, 2022, 2024])
        else:
            for g, style in ([(0, solid), (1, open_)] if c in first else [(1, solid), (0, open_)] if len(s) == 2 else [(0, solid)]):
                a.plot(x, s[g], **style, label=words[c][g] if c in words else None)
            a.set_xlim(0, 100), a.set_xticks([0, 50, 100])
            if c in words:
                a.legend(frameon=False, fontsize=7.5, loc="upper center", handlelength=1.8, borderaxespad=0, labelspacing=.1)
        a.set_ylim(8, 150), a.set_yticks([20, 50, 80])
        a.set_title(f"{no}\n{name}", fontsize=8.5, linespacing=1.05)
        a.tick_params(labelsize=8)
        if i > 9:
            a.set_xlabel("Year" if c == "vanished" else "Rank of sentiment (%)", fontsize=8.5)
        else:
            a.set_xticklabels([])  # same scale as the last row
        if i % 5 == 0:
            a.set_ylabel("Hint right (%)" if c == "vanished" else "Price rises (%)", fontsize=8.5)
    fig.tight_layout(h_pad=.3, w_pad=.5)
    fig.savefig(F.OUT / "v09_cases_SYNTHETIC.png")


def pay():
    """Left: how often the hint is found. Right: what each way of working gains or loses, named at the end of its line."""
    p = F.load("advice_forecast.json")["planted"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.9, 2.55), gridspec_kw={"width_ratios": [1, 1.6]})
    H, pos = (53, 55, 57, 60, 65), np.arange(5)
    for k, (first, lab, ls, mk) in enumerate(((2, "hint in sentiment", "-", "o"), (7, "hint in volatility", "--", "s"), (12, "only in both together", ":", "^"))):
        a.plot(pos, [p["exactly right, %"]["RAMBU"][f"BP{first + j:02d}"] for j in range(5)], color="k", ls=ls, marker=mk, ms=4, lw=1, mfc=("k", "white", ".6")[k], label=lab)
    a.set_xticks(pos, H), a.set_ylim(0, 128), a.set_yticks(range(0, 101, 20))
    a.set_title("Does RAMBU find the hint?", fontsize=10)
    a.set_xlabel("Hint right on (% of days)"), a.set_ylabel("Hint found (%)")
    a.legend(frameon=False, fontsize=8, loc="upper left", borderaxespad=.1, handlelength=1.6)
    H, pos = (50, *H), np.arange(6)
    b.axhspan(-1.1, 0, color=".93", lw=0), b.axhline(0, color=".4", lw=.8)
    for w, lab, ls, mk, c, fc, lw, y in (("always", "Always random forest", "--", "s", ".45", "white", 1, 1.93), ("usual trial", "Usual trial", ":", "^", ".45", ".6", 1, 1.33), ("strict trial", "Strict trial", "-.", "D", "k", "white", 1, .51), ("RAMBU", "RAMBU", "-", "o", "k", "k", 1.8, 1.64)):
        v = np.array([p["by strength"][w][str(h)] for h in H])
        b.errorbar(pos, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], color=c, ls=ls, marker=mk, ms=4, lw=lw, mfc=fc, capsize=1.5, elinewidth=.8)
        b.text(5.17, y, lab, va="center", fontsize=9, fontweight="bold" if w == "RAMBU" else "normal")
    b.text(-.2, .17, "better than the random walk", fontsize=8, style="italic"), b.text(5.1, -.95, "worse than the random walk", fontsize=8, style="italic", ha="right")
    b.set_xticks(pos, ["no hint", *map(str, H[1:])]), b.set_xlim(-.3, 7.3), b.set_ylim(-1.1, 2.1)
    b.set_title("Does following the advice pay?", fontsize=10)
    b.set_xlabel("Hint right on (% of days)", x=.37), b.set_ylabel("Gain (%)")
    fig.tight_layout(w_pad=1.2)
    fig.savefig(F.OUT / "v09_forecast_SYNTHETIC.png")


def bitcoin():
    """Same panels as figures_ijies.series, but lower, to save room."""
    sub, save = plt.subplots, plt.Figure.savefig
    plt.subplots = lambda *a, **k: sub(*a, **{**k, "figsize": (6.9, 3.2)})
    def smaller(self, path, **k):
        for a in self.axes:
            a.yaxis.label.set_fontsize(7.5)
        save(self, F.OUT / "v09_bitcoin.png", **k)
    plt.Figure.savefig = smaller
    try:
        F.series()
    finally:
        plt.subplots, plt.Figure.savefig = sub, save


if __name__ == "__main__":
    bitcoin(), flow(), cases(), pay()

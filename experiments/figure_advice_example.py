"""Figure 5 of draft 10: what RAMBU advises for three example series (SYNTHETIC).
The first draw of three cases, two years of training (July 2022 to June 2024); the draw was fixed beforehand, not searched for. Output: results/figures/v10_advice_SYNTHETIC.png"""
import numpy as np
from scipy.stats import rankdata

import figures_ijies as F
import rambu_v5 as R
from figures_ijies import Rectangle, plt
from two_covariates import make

GROUPS = (("Linear", .01), ("Trees", .02), ("LSTM,\nTFT", .04), ("Dense", .24))  # limits of Table 5
CASES = (("none", "No hint (SC01)"), ("both 70", "Hint only in both together (SC12)"), ("sentiment 70", "Hint in sentiment (SC04)"))

fig, axes = plt.subplots(2, 3, figsize=(7.4, 2.5), gridspec_kw={"height_ratios": [1.15, 1]})
for (case, title), a, b in zip(CASES, *axes):
    d = make(case, 1)
    day = np.array([str(x)[:10] for x in d["days"]])
    s = (day >= "2022-07-01") & (day < "2024-07-01")
    d = {k: np.asarray(v)[s] for k, v in d.items()}
    r = R.assess(d["ret"], {"sentiment": d["sent"], "volatility": d["lvol"]})
    place = np.minimum((rankdata(d["sent"]) - .5) / s.sum() * 5, 4).astype(int)[:-1]
    up, state = d["ret"][1:] > 0, d["high_vol"][:-1] > 0
    for g, lab, ls, mk, c in (((state, "high volatility", "-", "o", "k"), (~state, "low volatility", "--", "s", ".45")) if case == "both 70" else ((np.ones(len(up), bool), None, "-", "o", "k"),)):
        a.plot(np.arange(10, 100, 20), [100 * up[g & (place == i)].mean() for i in range(5)], color=c, ls=ls, marker=mk, ms=3.5, lw=1.1, label=lab)
    a.axhline(50, color=".7", lw=.8, zorder=0), a.set_ylim(15, 118), a.set_yticks([20, 50, 80]), a.set_xticks([0, 50, 100])
    a.tick_params(labelsize=8), a.set_title(title, fontsize=9.5), a.set_xlabel("Rank of sentiment (%)", fontsize=8.5, labelpad=1)
    if case == "none":
        a.set_ylabel("Price rises (%)", fontsize=8.5)
    if case == "both 70":
        a.legend(frameon=False, fontsize=7.5, loc="upper center", ncol=2, columnspacing=.8, handlelength=1.6, borderaxespad=0)
    S, use = r["strength"], r["advised"]
    ok = [bool(use) and S > lim for _, lim in GROUPS]
    print(case, use, round(S, 3), ok)
    b.axis("off"), b.set_xlim(0, 4), b.set_ylim(0, 3)
    b.text(2, 2.72, f"Strength {S:.3f}" if use else "No covariate found", ha="center", va="center", fontsize=8.5)
    for i, ((name, lim), yes) in enumerate(zip(GROUPS, ok)):
        b.add_patch(Rectangle((i + .04, .85), .92, 1.5, fc=".25" if yes else "white", ec=".25" if yes else ".7", lw=.8))
        b.text(i + .5, 1.6, name, ha="center", va="center", fontsize=8, color="white" if yes else ".5", linespacing=1)
    b.text(2, .35, "Use " + ("both covariates" if len(use) == 2 else use[0]) + ", try the dark groups" if any(ok) else "Stay with the random walk", ha="center", va="center", fontsize=9, fontweight="bold")
fig.tight_layout(h_pad=.3, w_pad=1)
fig.savefig(F.OUT / "v10_advice_SYNTHETIC.png")

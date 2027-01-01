"""Fixed numbers of the synthetic cases, so that text, tables, code and stored rows can be matched. Writes data/synthetic/case_numbers.csv.
SC = fully made directions and covariates in new order; BP = real Bitcoin days with planted directions (plan section 40, EXP-055). Numbers are never reused; new cases go at the end."""
import csv

import engine as E
import rambu_ablation as A
from rambu_v3_test import ALL
from rambu_v5_test import LATE, WEAK
from two_covariates import CASES, EXTRA, LINKED, SHAPES

KINDS = ("sentiment", "volatility", "both")
TRAPS = ["sentiment 52", "follows the price", "size only", "already in the price", "vanished"]
TELLS = {"none": "nothing", "sentiment": "high or low sentiment", "volatility": "high or low volatility", "both": "both covariates together, neither alone", "extreme": "sentiment far from its middle", "bands": "alternating ranges of sentiment",
         "islands": "two separate ranges of sentiment", "wave": "skewed wave of sentiment", "local": "high sentiment only; nothing on other days", "mixed": "extreme sentiment together with volatility",
         "echo": "nothing; sentiment follows the price of the same day", "size": "nothing; sentiment tells the size of the next movement", "own": "the past of the price, which sentiment repeats", "vanished": "sentiment, until June 2022", "linked": "sentiment; volatility goes along with it"}
ORDER = [("no hint", ["none"]), *((k if k != "both" else "only together", [f"{k} {h}" for h in (60, 65, 70, 80)]) for k in KINDS), ("extreme sentiment", ["extreme 60", "extreme 70"]), ("unforeseen shape", ["unforeseen 70", "unforeseen 80"]),
         ("trap", TRAPS), ("new shape", list(SHAPES)), ("linked covariates", list(LINKED)), ("delayed hint", list(LATE)), ("weak hint, forecasts only", WEAK)]
BOTH = ("both", "mixed")


def rows():
    every, out = CASES | EXTRA | SHAPES | LINKED, []
    for family, names in ORDER:
        for c in names:
            kind, hit = every.get(c, ("late", .65))
            tells = TELLS.get(kind, "sentiment " + c.replace(" back", " before"))
            right = "random walk" if kind in ("none", "echo", "size", "own") or c == "sentiment 52" else "sentiment while it holds, then random walk" if kind == "vanished" else "both" if kind in BOTH else "volatility" if kind == "volatility" else "sentiment"
            use = "; ".join(t for t, q in (("30 cases", ALL), ("22 compared cases", A.SCORED)) if c in q) or "additional"
            out.append([f"SC{len(out) + 1:02d}", family, c, tells, round(100 * hit), right, use])
    n = len(out)
    plan = [("no hint", "planted none", "nothing", 50, "random walk")] + [("only together" if k == "both" else k, f"planted {k} {h}", TELLS[k], h, k) for k in KINDS for h in (53, 55, 57, 60, 65)] + [("vanished", "planted vanished", "sentiment, in the first half of training only", 65, "random walk")]
    return out + [[f"BP{i:02d}", *p, "EXP-055"] for i, p in enumerate(plan, 1)], n


if __name__ == "__main__":
    R, n = rows()
    names = [r[2] for r in R[:n]]
    assert len(set(names)) == n and set(names) == set(CASES | EXTRA | SHAPES | LINKED) | set(LATE) | set(WEAK), set(CASES | EXTRA | SHAPES | LINKED) ^ set(names)
    assert set(names[:30]) == set(ALL) and set(names[:22]) == set(A.SCORED)
    with open(E.ROOT / "data/synthetic/case_numbers.csv", "w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows([["number", "family", "name_in_code", "what_tells_the_direction", "right_on_percent_of_days", "right_advice", "used_in"], *R])
    for r in R:
        print(" | ".join(map(str, r)))

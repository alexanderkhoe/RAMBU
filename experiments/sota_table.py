"""State-of-the-art table with two versions per method: as published, and adapted by us (D-048). SYNTHETIC; stored runs only, nothing is fitted here.
Draws 41 to 70, 22 cases. Writes results/sota_two_versions.json, tables/sota_two_versions.csv and sota_two_versions.md; checks itself against the earlier result files."""
import csv
import json

import numpy as np

import engine as E
import nonlinear_granger as N
import rambu_ablation as A
import rambu_fede as F
from rambu_sota import level
from rambu_v4_test import limit

ROWS = [("RAMBU v5", "this work", "", "v5"),
        ("Linear test after Granger's definition", "as published", "[1]", "granger"), ("Linear test after Granger's definition", "adapted", "product of the two covariates added", "granger_product"),
        ("Nonlinear Granger test", "as published", "[2]", "P1"), ("Nonlinear Granger test", "adapted", "direction and ranks, additive form, both covariates asked together", "P3"),
        ("MAPS", "as published", "[3]", "M1"), ("MAPS", "adapted", "ranks, one past day", "M2"),
        ("FEDE", "as published", "[4]", "F1"), ("FEDE", "adapted", "direction, fall of the error one day ahead instead of its entropy measure", "day one direction")]
PARTS = {"all": A.SCORED, "weak": A.GROUPS["links of 60%"], "extreme": A.GROUPS["extreme sentiment"], "unforeseen": A.GROUPS["unforeseen shape"], "vanished": ["vanished"], "both": [c for c in A.SCORED if c.startswith("both")]}
REFS = """1. C. W. J. Granger, "Investigating Causal Relations by Econometric Models and Cross-spectral Methods", Econometrica 37(3), 424-438, 1969. doi:10.2307/1912791
2. A. Péguin-Feissolle, B. Strikholm, T. Teräsvirta, "Testing the Granger Noncausality Hypothesis in Stationary Nonlinear Models of Unknown Functional Form", Communications in Statistics - Simulation and Computation 42(5), 1063-1087, 2013. doi:10.1080/03610918.2012.661500
3. Y. Shu, V. Lampos, "Model-Agnostic Predictability Quantification of Multivariable Time Series", arXiv:2610.33209, 2026 (preprint)
4. A. Velichko, "Beyond RMSE and Granger Gain: Multi-Horizon Forecast-Error Entropy for Nonlinear Predictive Coupling", arXiv:2610.18390, 2026 (preprint)"""

R = {e: A.read(e) for e in ("EXP-040", "EXP-043", "EXP-046", "EXP-050", "EXP-054")}
draws, T = range(41, 71), {}


def put(w, rows, say):
    T[w] = {c: np.array([np.mean([sorted(say(rows[c, k, h])) == sorted(A.answer(c, h)) for h in range(6)]) for k in draws]) for c in A.SCORED}


null = lambda e, part="calibrate": list(R[e][part].values())
q5 = limit(null("EXP-050"), "v5")
put("v5", R["EXP-050"]["evaluate"], lambda r: [q for q in r["advice"]["v5"][q5].split("+") if q])
for w in ("M1", "M2"):
    x = A.calibrated(null("EXP-040"), w)
    put(w, R["EXP-040"]["evaluate"], lambda r: A.advice(r, w, x))
for w in ("F1", "day one direction"):
    x = F.limits(F.values(null("EXP-043"), w))
    put(w, R["EXP-043"]["evaluate"], lambda r: F.advise(F.values([r], w)[0], x))
for e, c, v, names in (("EXP-046", "calibrate", "evaluate", ("granger", "granger_product")), ("EXP-054", "calibrate old", "evaluate old", N.VERSIONS)):
    for w in names:
        x = level(null(e, c), w)
        put(w, R[e][v], lambda r: [k for k, p in r["tests"][w].items() if p <= x])

load = lambda n: json.loads((E.ROOT / "results" / n).read_text(encoding="utf-8"))
share = lambda w, c: 100 * A.over(T, w, c)
sota, gr, fede = load("rambu_sota_v5.json")["table"], load("nonlinear_granger.json")["draws of MAPS and FEDE"]["table"], load("rambu_fede.json")
for w in T:
    was = fede[w]["all"] if w == "day one direction" else (gr if w in N.VERSIONS else sota)[w]["22 cases" if w in N.VERSIONS else "all"][0]
    assert abs(share(w, A.SCORED).mean() - was) < .051, (w, was)

out = [{"method": m, "version": v, "note": n, "id": w} | {p: [round(float(share(w, c).mean()), 1), round(float(share(w, c).std(ddof=1)), 1)] for p, c in PARTS.items()}
       | ({} if w == "v5" else {"v5 minus": A.gap(A.over(T, "v5", A.SCORED), A.over(T, w, A.SCORED), len(ROWS) - 1)}) for m, v, n, w in ROWS]
(E.ROOT / "results/sota_two_versions.json").write_text(json.dumps({"label": "SYNTHETIC, exploratory; 30 draws, mean and standard deviation; difference corrected for 8", "rows": out}, indent=1), encoding="utf-8")
with open(E.ROOT / "results/tables/sota_two_versions.csv", "w", encoding="utf-8", newline="") as f:
    z = csv.writer(f)
    z.writerow(["method", "version", "note", *(f"{p}_{s}" for p in PARTS for s in ("mean", "sd")), "v5_minus", "low", "high"])
    for r in out:
        z.writerow([r["method"], r["version"], r["note"], *(x for p in PARTS for x in r[p]), *r.get("v5 minus", ["", "", ""])])
md = ["# State of the art beside RAMBU v5, two versions per method", "", "SYNTHETIC. Share of half-years with exactly the right advice (%), 30 draws, 22 cases; mean ± standard deviation over draws. Made by `experiments/sota_table.py`; do not edit.", "",
      "| Method | Version | All cases | Weak hints | Extreme values | Unforeseen shape | Vanished hint | Both together | v5 minus (corrected interval) |", "|---|---|---|---|---|---|---|---|---|"]
for r in out:
    ref = f" {r['note']}" if r["version"] == "as published" else ""
    d = r.get("v5 minus")
    md.append(f"| {r['method']}{ref} | {r['version']} | {r['all'][0]} ± {r['all'][1]} | " + " | ".join("not asked*" if r["id"] == "P1" and p == "both" else str(r[p][0]) for p in list(PARTS)[1:]) + f" | {f'{d[0]:.1f} ({d[1]:.1f} to {d[2]:.1f})' if d else ''} |")
md += ["", "*This form asks about one covariate at a time; the joint cases count as wrong in the total.", "", "**What was adapted:** " + "; ".join(f"{r['method']}: {r['note']}" for r in out if r["version"] == "adapted") + ".", "", "**To be said with the table**", "",
       "- Adapted versions are ours and are not state of the art (D-047, D-048). All methods have the same limit on false advice (5% of half-years without a hint).",
       "- The decision rules of MAPS and FEDE are ours in both versions; their papers give scores. MAPS as published is our code with the official settings, checked against the official code; FEDE ran with the official code.",
       "- \"As published\" for the linear row means Granger's definition; his paper gives no test. Lags by BIC and the Wald test need a reference of their own.",
       "- Chosen after the results were seen, in favour of the rival: the best of three adapted nonlinear tests and the FEDE form one day ahead (post hoc).",
       "- v5 was designed after earlier versions had been judged on these draws. On 60 new draws: v5 92.5, nonlinear test 52.3 as published and 84.3 adapted; the other methods were not run there.",
       "- The hints act one day ahead on the direction. FEDE is meant for effects that change with the horizon.",
       "- On weak hints v5 is not the best: see the column.", "", "## References", "", REFS, ""]
(E.ROOT / "results/sota_two_versions.md").write_text("\n".join(md), encoding="utf-8")
print("\n".join(md[4:16]))

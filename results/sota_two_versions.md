# State of the art beside RAMBU v5, two versions per method

SYNTHETIC. Share of half-years with exactly the right advice (%), 30 draws, 22 cases; mean ± standard deviation over draws. Made by `experiments/sota_table.py`; do not edit.

| Method | Version | All cases | Weak hints | Extreme values | Unforeseen shape | Vanished hint | Both together | v5 minus (corrected interval) |
|---|---|---|---|---|---|---|---|---|
| RAMBU v5 | this work | 93.3 ± 2.7 | 78.0 | 95.6 | 96.9 | 88.9 | 92.2 |  |
| Linear test after Granger's definition [1] | as published | 59.5 ± 2.9 | 62.0 | 5.3 | 2.8 | 51.7 | 1.8 | 33.8 (31.9 to 36.0) |
| Linear test after Granger's definition | adapted | 76.0 ± 2.4 | 88.9 | 4.2 | 1.7 | 51.1 | 96.4 | 17.2 (15.6 to 19.1) |
| Nonlinear Granger test [2] | as published | 51.5 ± 4.0 | 12.0 | 30.0 | 13.9 | 66.1 | not asked* | 41.8 (39.2 to 44.4) |
| Nonlinear Granger test | adapted | 85.8 ± 3.4 | 82.0 | 89.2 | 31.7 | 55.6 | 93.2 | 7.5 (5.6 to 9.3) |
| MAPS [3] | as published | 50.5 ± 3.5 | 13.1 | 16.1 | 3.9 | 75.0 | 21.5 | 42.8 (40.8 to 44.8) |
| MAPS | adapted | 85.5 ± 2.7 | 56.7 | 78.9 | 95.0 | 58.9 | 80.4 | 7.8 (5.9 to 9.6) |
| FEDE [4] | as published | 40.0 ± 2.3 | 2.8 | 15.0 | 46.7 | 85.6 | 10.0 | 53.3 (51.6 to 54.9) |
| FEDE | adapted | 75.2 ± 2.2 | 29.6 | 68.6 | 97.5 | 91.1 | 48.9 | 18.1 (16.7 to 19.6) |

*This form asks about one covariate at a time; the joint cases count as wrong in the total.

**What was adapted:** Linear test after Granger's definition: product of the two covariates added; Nonlinear Granger test: direction and ranks, additive form, both covariates asked together; MAPS: ranks, one past day; FEDE: direction, fall of the error one day ahead instead of its entropy measure.

**To be said with the table**

- Adapted versions are ours and are not state of the art (D-047, D-048). All methods have the same limit on false advice (5% of half-years without a hint).
- The decision rules of MAPS and FEDE are ours in both versions; their papers give scores. MAPS as published is our code with the official settings, checked against the official code; FEDE ran with the official code.
- "As published" for the linear row means Granger's definition; his paper gives no test. Lags by BIC and the Wald test need a reference of their own.
- Chosen after the results were seen, in favour of the rival: the best of three adapted nonlinear tests and the FEDE form one day ahead (post hoc).
- v5 was designed after earlier versions had been judged on these draws. On 60 new draws: v5 92.5, nonlinear test 52.3 as published and 84.3 adapted; the other methods were not run there.
- The hints act one day ahead on the direction. FEDE is meant for effects that change with the horizon.
- On weak hints v5 is not the best: see the column.

## References

1. C. W. J. Granger, "Investigating Causal Relations by Econometric Models and Cross-spectral Methods", Econometrica 37(3), 424-438, 1969. doi:10.2307/1912791
2. A. Péguin-Feissolle, B. Strikholm, T. Teräsvirta, "Testing the Granger Noncausality Hypothesis in Stationary Nonlinear Models of Unknown Functional Form", Communications in Statistics - Simulation and Computation 42(5), 1063-1087, 2013. doi:10.1080/03610918.2012.661500
3. Y. Shu, V. Lampos, "Model-Agnostic Predictability Quantification of Multivariable Time Series", arXiv:2610.33209, 2026 (preprint)
4. A. Velichko, "Beyond RMSE and Granger Gain: Multi-Horizon Forecast-Error Entropy for Nonlinear Predictive Coupling", arXiv:2610.18390, 2026 (preprint)

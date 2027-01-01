# RAMBU: can a covariate help machine learning beat the random walk in Bitcoin forecasting?

Data, code and stored results of the study *RAMBU: Assessing Whether Covariates Can Help Machine Learning Beat the Random Walk in Bitcoin Forecasting* by Alexander Agung Santoso Gunawan and Michael, Bina Nusantara University (manuscript in preparation, not yet peer reviewed).

RAMBU (*Randomness-Aware Model recommendation Based on covariate Usefulness*) is used **before** a forecasting model is trained. It looks at the daily returns and at two covariates, here daily tweet sentiment and 30-day volatility, and answers three questions:

1. Does a covariate tell something about the direction of the next day that the past of the price does not?
2. Does that hint still hold, and how strong is it?
3. Which groups of models are worth trying? If no covariate helps, the advice is the random walk.

RAMBU does not forecast, and nothing here is investment advice.

## Start here

```bash
pip install -r requirements.txt
python -m pytest tests -q
```

```python
from rambu import assess, advise
result = assess(returns, {"sentiment": s, "volatility": v})   # equal length, value t known at the close of day t
print(advise(result))
```

| Notebook | What it shows |
|---|---|
| [`01_method_and_bitcoin`](notebooks/01_method_and_bitcoin.ipynb) | The real data, the method step by step, and its advice on Bitcoin |
| [`02_testing`](notebooks/02_testing.ipynb) | The synthetic data and how often the advice is right |
| [`03_ablation`](notebooks/03_ablation.ipynb) | What is lost when one part of RAMBU is taken out |
| [`04_comparison`](notebooks/04_comparison.ipynb) | RAMBU beside linear and nonlinear Granger tests, MAPS, FEDE and transfer entropy |
| [`05_forecasting_models`](notebooks/05_forecasting_models.ipynb) | Forecasts of the models on Bitcoin, gains per model group, and what the advice is worth in forecast error |

Each notebook runs a small part live, makes its tables from the stored runs, and checks them against the stored results. They need no GPU and run in a few minutes; in Google Colab the first cell fetches this repository.

## Content

| Folder | Content |
|---|---|
| `rambu.py` | The method in one file (NumPy and SciPy only) |
| `data/real` | Bitcoin: daily close, return, 30-day volatility and mean tweet sentiment |
| `data/synthetic` | **Synthetic** series with known hints; the correct advice is in `cases.csv` |
| `data/metadata` | Dataset card, data dictionary, checksums |
| `experiments` | The code of the experiments, as it was run |
| `configs` | Settings of every run |
| `runs` | Stored rows of every run used here, with date, script, setting, seed and status (`runs.csv`) |
| `results` | Result files and figures of the paper |
| `tests` | Tests, including the equality of `rambu.py` and the code of the experiments |

`experiments/rambu_v5.py` is the version of RAMBU in the paper; `rambu.py` is the same calculation with explanations. Files of earlier versions (`rambu2`, `rambu3`, `rambu_v2` to `rambu_v4`) are kept because later scripts use functions from them. Comments that mention a "plan" refer to internal notes that are not part of this package.

## Making the results again

```bash
python experiments/unpack_runs.py                 # once
python experiments/rambu_v5_test.py rules         # results/rambu_v5.json
python experiments/rambu_v5_ablation.py rules     # results/rambu_v5_ablation.json
python experiments/nonlinear_granger.py rules     # results/nonlinear_granger.json
python experiments/sota_table.py                  # results/sota_two_versions.*
python experiments/advice_forecast.py rules       # results/advice_forecast.json
python experiments/rivals_new.py rules            # results/rivals_new.json
python experiments/fede_new.py rules              # results/fede_new.json
python experiments/figure_advice_example.py       # Figure 5, results/figures/v10_advice_SYNTHETIC.png
python experiments/rerun.py EXP-048-R001          # runs an experiment again, in my_runs/
```

The assessments take minutes on a laptop. The forecasts need `requirements-forecast.txt` and take hours. FEDE was run with the code of its author, first in Google Colab (`experiments/colab_fede.ipynb`, text in Indonesian) and for the new draws on the laptop (`experiments/fede_new.py`). To run it again, install `lightgbm==4.6.0` and unpack the archive of its author into `external/fede_v1.0.0/src`.

## Read this before using the results

- **Synthetic data are not market data.** The direction of each day was made to follow a hint; only the sizes of the moves are those of Bitcoin. They test a method and say nothing about the market.
- Only the forecasts on Bitcoin by the main models (`EXP-008`) followed a protocol fixed in advance. Everything else, including all tests of RAMBU, is exploratory.
- RAMBU was improved several times on synthetic data. The final version was tested on draws not used before, but the first comparison with the known methods (`EXP-040` to `EXP-054`) uses draws on which earlier versions had been judged. The second one (`EXP-056`, `EXP-058`) uses 20 draws that played no part in the development.
- The adapted forms of the known methods, and the decision rules for MAPS and FEDE, are ours and not those of their authors.
- All runs of the experiments in this package were completed. The whole project registered 352 runs, of which 13 failed, 20 were invalidated, 4 were interrupted and 55 were planned but not started; those belong to other experiments.
- The study covers one asset, two covariates and the years 2020 to 2024.

## What is not included

- **Tweets.** They were released without a licence with our earlier study at <https://github.com/michaelmikeee/Tide-Finbert-Cryptocurrency-Tweets>. Here only the daily mean of their sentiment is given, without text, names or links.
- **Code of others.** MAPS: <https://github.com/ClaudiaShu/MAPS>. FEDE: <https://zenodo.org/records/23330544>. TiRex-2 weights: see its authors. Our own version of the MAPS score is in `experiments/rambu_ablation.py`.

## Licence and citation

Copyright (c) 2027 Alexander Agung Santoso Gunawan and Michael.

Code and notebooks: GNU Affero General Public License, version 3 only (AGPL-3.0-only), see [`LICENSE`](LICENSE). You may use, change and share the code; if you distribute a changed version or offer it to users over a network, you must make its source code available to them under the same licence. The code comes without any warranty.

Synthetic data, daily mean sentiment, metadata and stored results: CC BY 4.0, see [`LICENSE-DATA.md`](LICENSE-DATA.md). The closing price comes from Yahoo Finance and is covered by neither; the terms of that source apply.

Please cite the paper (see `CITATION.cff`). Parts of the code and documentation were written with the help of an AI assistant (Claude, Anthropic) under the direction of the authors.

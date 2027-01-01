# Dataset card

## Real data: `data/real/bitcoin_daily.csv`

| | |
|---|---|
| Unit | One calendar day of Bitcoin in US dollars |
| Period | 30 November 2017 to 31 December 2024; covariates from 1 January 2020 |
| Price | Closing price from Yahoo Finance (BTC-USD), retrieved on 29 December 2026 |
| Return and volatility | Computed from the price: daily log return, and its standard deviation over the last 30 days |
| Sentiment | Mean FinBERT score of the distinct cleaned tweets of the day, between -1 (negative) and 1 (positive) |
| Missing days | None |

The days before 2020 are needed only for the sizes of the moves in the synthetic data.

**How the tweets were collected.** Posts on X (Twitter) with the keyword "bitcoin" were collected with tweet-harvest, about 20 a day, 35,341 in all. The date of collection, the version of the tool and the order in which the platform showed the posts are not known. The daily mean therefore describes this small sample and not the mood of all users.

**Rights.** The daily mean sentiment is under CC BY 4.0 (`LICENSE-DATA.md`). The price belongs to its source, and its terms apply. Tweets are not included; only daily means are given.

**Known limits.** The sample of tweets is small, its selection is unknown, and there is no sentiment after 2024.

## Synthetic data: `data/synthetic`

**SYNTHETIC.** Every file carries this word in its name or in `cases.csv`. The sizes of the daily moves are those of Bitcoin, in their real order. The directions were made so that a known hint tells the direction of the next day on a known share of the days. Sentiment values are drawn from the real daily values; volatility is computed from the made price as on Bitcoin. The series contain knowledge of the future by design and must never be used to forecast a market.

| File | Content |
|---|---|
| `cases.csv` | Every case: what tells the direction, how often it is right, and the correct advice |
| `case_numbers.csv` | The numbers used in the paper (SC01 to SC39, BP01 to BP17) and the names used in code and files |
| `SYNTHETIC_testing.npz` | 34 cases, draws 271 to 330 |
| `SYNTHETIC_ablation.npz` | 34 cases, draws 331 to 390 |
| `SYNTHETIC_comparison.npz` | 22 cases, draws 41 to 70 |
| `SYNTHETIC_new_draws.npz` | 30 cases, draws 391 to 410, for the comparison with known methods |
| `SYNTHETIC_no_hint.npz` | Series without a hint, used to set the limit of false advice |
| `SYNTHETIC_delayed_hints.npz` | 1,600 series whose hint acts two or three days later |
| `SYNTHETIC_example_draw_271.csv.gz` | One draw of every case as a plain table |

`experiments/synthetic_store.py` reads the files. `experiments/two_covariates.py` makes every series again from its case and draw number, including draws that are not stored here (1 to 10, 71 to 80 and 411 to 450).

The cases BP01 to BP17 are hints planted in the real Bitcoin days: sizes, sentiment and volatility stay as they were and only the directions are made. They are not stored as a file; `experiments/advice_forecast.py` makes them again from their case and repeat number.

**Rounding.** Sentiment is stored with about seven digits to keep the files small, so two days can become equal. All 24,480 stored answers of the final version on the testing and ablation sets come out the same from these files; the strength differs by less than 0.0001. The generator gives the unrounded series.

**Correct advice by half-year.** The test period has six half-years from 2022 to 2024, each with the 731 days before it for training. In the case `vanished` the hint ends on 30 June 2022, so the correct advice changes from sentiment to the random walk from the third half-year on.

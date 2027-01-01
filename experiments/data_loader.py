"""Daily Bitcoin data of the package. The tweets behind the sentiment are not redistributed; see data/metadata/dataset_card.md."""
import csv
import datetime as dt
from pathlib import Path

import numpy as np

DAILY = Path(__file__).resolve().parents[1] / "data/real/bitcoin_daily.csv"


def _rows():
    with open(DAILY, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_yahoo(updated=True):
    r = _rows()
    return {"date": [dt.date.fromisoformat(x["date"]) for x in r], "close": np.array([float(x["close"]) for x in r])}


def load_sentiment(days):
    s = {dt.date.fromisoformat(x["date"]): x["sentiment"] for x in _rows()}
    return np.array([float(s[d]) for d in days])

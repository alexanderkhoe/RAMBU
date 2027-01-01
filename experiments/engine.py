"""Protocol E forecasting engine: one-day-ahead log returns of Bitcoin. Details: 05_methodology/implementation_spec.md."""
import csv
import datetime as dt
import logging
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")  # no C++ compiler here
os.environ.setdefault("HF_HUB_OFFLINE", "1")  # weights are local; never contact the hub
import numpy as np
import pandas as pd
try:  # needed for the forecasting models only; RAMBU itself runs without them
    import torch
    from darts import TimeSeries
    from darts.models import BlockRNNModel, NBEATSModel, TiDEModel, TiRex2Model
except ImportError:
    torch = TimeSeries = None

ROOT = Path(__file__).resolve().parents[1]
from data_loader import load_sentiment, load_yahoo  # noqa: E402
from volatility import log_returns, rolling_std  # noqa: E402

warnings.filterwarnings("ignore")
for _n in ("pytorch_lightning", "pytorch_lightning.utilities.rank_zero", "lightning.pytorch.utilities.rank_zero", "darts"):
    logging.getLogger(_n).setLevel(logging.ERROR)

START = dt.date(2020, 1, 1)
DEV_END, TEST_END = dt.date(2021, 12, 31), dt.date(2024, 12, 31)
FEATURES = {"P": (), "PS": ("sent",), "PV": ("lvol",), "PSV": ("sent", "lvol")}
TRAIN_DAYS = 731


def daily_sentiment(days):
    """Daily mean FinBERT score of the distinct cleaned tweets, as stored in data/real/bitcoin_daily.csv."""
    return load_sentiment(days)


def load_data(end):
    """Daily arrays from 2020-01-01 to `end`; nothing after `end` is returned."""
    y = load_yahoo(updated=True)
    ret = log_returns(y["close"])
    vol = rolling_std(ret, 30)
    a, b = y["date"].index(START), y["date"].index(end) + 1
    days = y["date"][a:b]
    return {"days": days, "close": y["close"][a:b], "ret": ret[a:b], "lvol": np.log(vol[a:b]), "sent": daily_sentiment(days)}


def standardise(v, a, b):
    m, s = v[a:b].mean(), v[a:b].std()
    return (v - m) / s, m, s


def design(data, feat, a, b):
    """Standardised target and covariates for training days a..b-1. Row t holds values known at the close of day t."""
    y, m, s = standardise(data["ret"], a, b)
    cov = [(np.arange(len(y)) - a) / (b - a - 1)] + [standardise(data[k], a, b)[0] for k in FEATURES[feat]]
    return y, np.column_stack(cov), m, s


def lag_table(y, x, window, rows):
    """Predictors for target days `rows`: returns and covariates of the `window` days before; the trend enters once."""
    return np.array([np.r_[y[t - window:t], x[t - 1, 0], x[t - window:t, 1:].ravel()] for t in rows])


def _series(days, v):
    return TimeSeries.from_times_and_values(pd.DatetimeIndex(days), np.asarray(v, "float32"))


def _trainer():
    return {"accelerator": "cpu", "enable_progress_bar": False, "logger": False, "enable_model_summary": False, "enable_checkpointing": False}


def build(name, c, seed):
    kw = dict(input_chunk_length=c["window"], output_chunk_length=1, n_epochs=c["epochs"], batch_size=32, optimizer_kwargs={"lr": c["lr"]},
              loss_fn=torch.nn.L1Loss(), random_state=seed, pl_trainer_kwargs=_trainer())
    if name == "tide":
        return TiDEModel(hidden_size=c["width"], dropout=c["dropout"], num_encoder_layers=1, num_decoder_layers=1, **kw)
    if name == "lstm":
        return BlockRNNModel(model="LSTM", hidden_dim=c["width"], n_rnn_layers=1, dropout=c["dropout"], **kw)
    if name == "nbeats":
        return NBEATSModel(num_stacks=2, num_blocks=1, num_layers=1, layer_widths=c["width"], dropout=c["dropout"], **kw)
    raise ValueError(name)


def xgb_forest(c, seed, threads, trees=300):
    """Random forest built by XGBoost, for when scikit-learn cannot be loaded: one round of parallel trees, no shrinkage and no penalty.
    Differs from scikit-learn: rows are drawn without replacement (63.2%), and splits use the sign of the error around the overall median instead of the full absolute error."""
    import xgboost
    return xgboost.XGBRegressor(objective="reg:absoluteerror", n_estimators=1, num_parallel_tree=trees, learning_rate=1., reg_lambda=0., max_depth=c["depth"] or 0, min_child_weight=c["leaf"],
                                subsample=.632, colsample_bynode=c["share"], tree_method="hist", max_bin=1024, random_state=seed, n_jobs=threads)


def forecast(data, name, c, feat, seed, a, b, e):
    """Train on days a..b-1 and forecast the returns of days b..e-1, each from the close of the day before."""
    y, x, m, s = design(data, feat, a, b)
    if name in ("ridge", "xgb", "rf", "xgbrf"):
        w = c["window"]
        X, Y, Z = lag_table(y, x, w, range(a + w, b)), y[a + w:b], lag_table(y, x, w, range(b, e))
        if name == "ridge":
            mu, my = X.mean(0), Y.mean()
            p = (Z - mu) @ np.linalg.solve((X - mu).T @ (X - mu) + c["penalty"] * np.eye(X.shape[1]), (X - mu).T @ (Y - my)) + my
        elif name == "xgbrf":
            p = xgb_forest(c, seed, torch.get_num_threads()).fit(X, Y).predict(Z)
        elif name == "rf":
            from sklearn.ensemble import RandomForestRegressor
            p = RandomForestRegressor(300, criterion="absolute_error", max_depth=c["depth"], min_samples_leaf=c["leaf"], max_features=c["share"],
                                      random_state=seed, n_jobs=torch.get_num_threads()).fit(X, Y).predict(Z)
        else:
            import xgboost
            p = xgboost.XGBRegressor(objective="reg:absoluteerror", n_estimators=c["trees"], max_depth=c["depth"], learning_rate=c["lr"], min_child_weight=c["child"],
                                     subsample=.8, colsample_bytree=.8, random_state=seed, n_jobs=torch.get_num_threads()).fit(X, Y).predict(Z)
        return np.asarray(p, float) * s + m
    model, ys, xs = build(name, c, seed), _series(data["days"][:e], y[:e]), _series(data["days"][:e], x[:e])
    model.fit(ys[a:b], past_covariates=xs[a:b])
    return _rolling(model, ys, xs, b, e, data) * s + m


def _rolling(model, ys, xs, b, e, data):
    h = model.historical_forecasts(ys, past_covariates=xs, start=b, retrain=False, forecast_horizon=1, last_points_only=True)
    assert [t.date() for t in h.time_index] == list(data["days"][b:e])
    return h.values()[:, 0].astype(float)


def tirex(data, context, feat, b, e):
    """Zero-shot TiRex-2: median forecasts of days b..e-1. Scaling constants come from the first 731 days or, if fewer, days before b."""
    y, x, m, s = design(data, feat, 0, min(b, TRAIN_DAYS))
    model = TiRex2Model(input_chunk_length=context, output_chunk_length=1, local_dir=ROOT / "models/TiRex-2", pl_trainer_kwargs=_trainer())
    ys, xs = _series(data["days"][:e], y[:e]), _series(data["days"][:e], x[:e])
    model.fit(ys[:b], past_covariates=xs[:b])
    return _rolling(model, ys, xs, b, e, data) * s + m


def refits(days):
    """(a, b, e) index triples: train on a..b-1, forecast b..e-1, for each half-year from 2022."""
    starts = [days.index(dt.date(y, mth, 1)) for y in range(2022, days[-1].year + 1) for mth in (1, 7)]
    return [(b - TRAIN_DAYS, b, e) for b, e in zip(starts, starts[1:] + [len(days)])]


def search_space(name):
    if name == "ridge":
        return [{"window": w, "penalty": p} for w in (7, 14, 30) for p in (1, 10, 100, 1000)]
    grid = {"window": (7, 14, 30), "depth": (3, 6, None), "leaf": (5, 20, 50), "share": (.1, .3, .6)} if name in ("rf", "xgbrf") else \
        {"window": (7, 14, 30), "lr": (.01, .03, .1), "depth": (2, 3, 5), "trees": (50, 150, 400), "child": (1, 10)} if name == "xgb" else \
        {"window": (7, 14, 30), "width": (32, 64, 128), "dropout": (0., .1, .3), "lr": (3e-4, 1e-3, 3e-3), "epochs": (10, 30, 100)}
    r, out = np.random.default_rng(2026), []
    while len(out) < 12:
        c = {k: v[int(r.integers(len(v)))] for k, v in grid.items()}
        if c not in out:
            out.append(c)
    return out

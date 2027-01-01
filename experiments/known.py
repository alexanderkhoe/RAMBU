"""TiRex-2 with the same information shown in another way: the value of day t is placed on row t+1 as a known covariate.
No future information is used: the row of target day t+1 holds only what was known at the close of day t."""
import numpy as np

import engine as E


def tirex_known(data, context, feat, b, e):
    y, x, m, s = E.design(data, feat, 0, min(b, E.TRAIN_DAYS))
    x = np.column_stack([x[:, 0], np.vstack([x[:1, 1:], x[:-1, 1:]])])  # the calendar trend stays, the rest moves one row down
    model = E.TiRex2Model(input_chunk_length=context, output_chunk_length=1, local_dir=E.ROOT / "models/TiRex-2", pl_trainer_kwargs=E._trainer())
    ys, xs = E._series(data["days"][:e], y[:e]), E._series(data["days"][:e], x[:e])
    model.fit(ys[:b], future_covariates=xs[:b])
    h = model.historical_forecasts(ys, future_covariates=xs, start=b, retrain=False, forecast_horizon=1, last_points_only=True)
    assert [t.date() for t in h.time_index] == list(data["days"][b:e])
    return h.values()[:, 0].astype(float) * s + m

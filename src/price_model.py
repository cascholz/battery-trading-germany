"""Day-ahead price forecasting models, refitted on a rolling basis (walk-forward).

Two feature sets:
- basic:    residual load, yesterday's prices, weekend, hour of day
- extended: adds load, solar and wind separately, public holidays and
            time of day as a number (useful for tree-based models)

Any scikit-learn regressor can be plugged into walk_forward_forecast.
"""

from datetime import date
from typing import Callable

import holidays
import pandas as pd
from sklearn.linear_model import LinearRegression

from src.forecasts import naive_forecast


def build_features(data: pd.DataFrame, extended: bool = False) -> pd.DataFrame:
    """One row per quarter-hour, using only information available before that day's auction.

    data: the combined market table (prices plus ENTSO-E forecasts).
    """
    price = data["price_eur_mwh"]
    idx = data.index

    X = pd.DataFrame(index=idx)
    X["residual_load_gw"] = data["residual_load_mw"] / 1000           # forecast for that quarter-hour
    X["price_yesterday"] = naive_forecast(price, 1).values            # same clock time, one day earlier
    daily_mean = price.groupby(idx.date).mean()
    yesterday = (pd.to_datetime(idx.date) - pd.Timedelta(days=1)).date
    X["mean_price_yesterday"] = pd.Series(yesterday).map(daily_mean).values
    X["weekend"] = (idx.dayofweek >= 5).astype(float)

    if extended:
        X["load_gw"] = data["load_forecast_mw"] / 1000
        X["solar_gw"] = data["solar_forecast_mw"] / 1000
        X["wind_gw"] = (data["wind_onshore_forecast_mw"] + data["wind_offshore_forecast_mw"]) / 1000
        de_holidays = holidays.Germany(years=sorted(set(idx.year)))   # nationwide public holidays
        X["holiday"] = pd.Series(idx.date, index=idx).map(lambda d: d in de_holidays).astype(float)
        X["time_of_day"] = idx.hour + idx.minute / 60                 # 0.0 to 23.75
        X["day_of_week"] = idx.dayofweek.astype(float)                # 0 = Monday

    # One yes/no column per hour of the day. Hour 0 is left out: the intercept covers it.
    hours = pd.get_dummies(idx.hour, prefix="hour", dtype=float).set_index(idx)
    return X.join(hours.drop(columns="hour_0"))


def walk_forward_forecast(
    data: pd.DataFrame,
    first_test_day: date,
    make_model: Callable = LinearRegression,
    extended: bool = False,
    refit_every_days: int = 1,
):
    """Forecast every day from first_test_day on, refitting the model as it goes.

    For each test day d: fit on all usable quarter-hours of the days before d
    (refitting every `refit_every_days` days), then predict the quarter-hours
    of d. Returns the forecasts and the last fitted model.
    """
    X = build_features(data, extended=extended)
    y = data["price_eur_mwh"]
    usable = X.notna().all(axis=1)          # the first day has no "yesterday" yet
    days = pd.Series(data.index.date, index=data.index)

    forecasts = []
    test_days = sorted(d for d in days.unique() if d >= first_test_day)
    for i, day in enumerate(test_days):
        if i % refit_every_days == 0:
            train = usable & (days < day)
            model = make_model().fit(X[train], y[train])
        test = days == day
        forecasts.append(pd.Series(model.predict(X[test]), index=X.index[test]))

    return pd.concat(forecasts).rename("forecast"), model

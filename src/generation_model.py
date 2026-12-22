"""Our own day-ahead forecast of German wind and solar generation, built from weather forecasts.

Physics first, then a regression for the weights:
- wind: each location's forecast wind speed goes through a turbine power curve,
  giving a capacity factor between 0 and 1,
- solar: each location's forecast irradiance, in kW/m²,
- national output = sum over locations of (effective capacity x that signal),
  with the capacities learned by least squares and constrained to be >= 0.
"""

from datetime import date, timedelta

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from src.weather_loading import LOCATIONS

TZ = "Europe/Berlin"

# Typical values for a modern turbine, in m/s
CUT_IN, RATED, CUT_OUT = 3.0, 12.0, 25.0

OFFSHORE = [n for n, (_, _, kind) in LOCATIONS.items() if kind == "offshore"]
ONSHORE = [n for n, (_, _, kind) in LOCATIONS.items() if kind == "onshore"]

TARGETS = {   # forecast column: (actual column, feature prefix, locations)
    "wind_offshore_mw": ("wind_offshore_actual_mw", "wind_cf", OFFSHORE),
    "wind_onshore_mw": ("wind_onshore_actual_mw", "wind_cf", ONSHORE),
    "solar_mw": ("solar_actual_mw", "irradiance", ONSHORE),
}


def power_curve(v):
    """Share of rated power a turbine produces at wind speed v (m/s)."""
    v = np.asarray(v, dtype=float)
    ramp = (v**3 - CUT_IN**3) / (RATED**3 - CUT_IN**3)
    return np.where((v < CUT_IN) | (v >= CUT_OUT), 0.0, np.where(v < RATED, ramp, 1.0))


def weather_features(weather: pd.DataFrame, periods: pd.DatetimeIndex) -> pd.DataFrame:
    """Turn hourly weather forecasts into one row per quarter-hour of the price data.

    Each delivery day only uses its own weather run (the one available before
    the auction). Values are interpolated in time to the middle of each
    quarter-hour. Irradiance is a mean over the preceding hour, so it is
    placed at the middle of that hour first.
    """
    mid = periods + pd.Timedelta(minutes=7.5)
    period_day = pd.Index(periods.date)
    rows = []
    for day, w in weather.groupby("delivery_day"):
        in_day = period_day == date.fromisoformat(day)
        if not in_day.any():
            continue
        t = mid[in_day].tz_convert("UTC").asi8
        out = pd.DataFrame(index=periods[in_day])
        t_wind = w.index.asi8
        t_sun = (w.index - pd.Timedelta(minutes=30)).asi8
        for name in LOCATIONS:
            speed = np.interp(t, t_wind, w[f"wind_speed_100m:{name}"].to_numpy())
            out[f"wind_cf:{name}"] = power_curve(speed)
            ghi = np.interp(t, t_sun, w[f"shortwave_radiation:{name}"].to_numpy())
            out[f"irradiance:{name}"] = np.clip(ghi, 0, None) / 1000      # kW/m²
            out[f"wind_speed:{name}"] = speed
        rows.append(out)
    return pd.concat(rows).sort_index()


def make_model():
    """Non-negative least squares without intercept: no output when there is no wind or sun."""
    return LinearRegression(positive=True, fit_intercept=False)


def walk_forward_generation(features: pd.DataFrame, actuals: pd.DataFrame, first_day: date):
    """Forecast wind and solar for every day from first_day on, refitting daily.

    For delivery day d the models are fitted on days up to d-2 only: at the
    auction on d-1 the actual generation of d-1 is not complete yet.
    Returns the forecasts (MW) and the last fitted models.
    """
    data = features.join(actuals)          # days without actuals yet (e.g. tomorrow) can still be predicted
    days = pd.Series(data.index.date, index=data.index)
    test_days = sorted(d for d in days.unique() if d >= first_day)

    forecasts, models = [], {}
    for day in test_days:
        train = days <= day - timedelta(days=2)
        test = days == day
        out = pd.DataFrame(index=data.index[test])
        for target, (actual_col, prefix, locs) in TARGETS.items():
            cols = [f"{prefix}:{n}" for n in locs]
            ok = train & data[actual_col].notna()
            models[target] = make_model().fit(data.loc[ok, cols], data.loc[ok, actual_col])
            out[target] = models[target].predict(data.loc[test, cols])
        forecasts.append(out)
    return pd.concat(forecasts), models

"""Simple price forecasts used as baselines.

A naive forecast assumes tomorrow looks like a day that has already been observed:
- "yesterday": each quarter-hour gets the price of the same quarter-hour one day earlier.
- "last week": the same quarter-hour on the same weekday one week earlier.

Every serious forecasting model has to beat these.
"""

import pandas as pd


def naive_forecast(prices: pd.Series, days_back: int) -> pd.Series:
    """Forecast each price with the price at the same time of day, `days_back` days earlier.

    Matching is done on local calendar date and clock time (e.g. 17:30), so a
    day with a clock change (92 or 100 quarter-hours) still lines up sensibly.
    Times with no match are filled from the previous quarter-hour.
    The first `days_back` days have no forecast and are left empty (NaN).
    """
    table = pd.DataFrame(
        {
            "date": prices.index.date,
            "time": prices.index.strftime("%H:%M"),
            "price": prices.values,
        }
    )
    # Look-up table: what was the price on a given date at a given clock time?
    lookup = table.drop_duplicates(["date", "time"]).set_index(["date", "time"])["price"]

    source_dates = pd.to_datetime(table["date"]) - pd.Timedelta(days=days_back)
    keys = list(zip(source_dates.dt.date, table["time"]))
    forecast = pd.Series(lookup.reindex(keys).values, index=prices.index)

    # Fill gaps from clock-change days, but only within a day that has data.
    has_source = forecast.groupby(forecast.index.date).transform(lambda d: d.notna().any())
    forecast = forecast.where(~has_source, forecast.groupby(forecast.index.date).ffill().bfill())
    forecast.name = f"forecast_{days_back}d"
    return forecast

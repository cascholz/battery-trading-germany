"""Download day-ahead forecasts of load, wind and solar for Germany from ENTSO-E.

These are the grid operators' own forecasts for the next day:
- load forecast: expected electricity demand
- wind and solar forecasts: expected generation from wind (onshore, offshore) and solar

From them we compute the residual load = load - wind - solar, the demand that
conventional plants still have to cover. Through the merit order, it is the
main driver of the shape of day-ahead prices.

Note on timing: a real trader can only use what is published before the
auction closes (about 12:00 the day before). The load forecast is due before
that; the wind and solar forecasts are due by 18:00 the day before and, as our
live log showed, typically appear only then, after the auction. That is why
the live pipeline trades on its own weather-based forecast (notebook 06).

Requires ENTSOE_API_KEY in the .env file at the project root.
"""

import os
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from entsoe import EntsoePandasClient
from entsoe.exceptions import NoMatchingDataError

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
TZ = "Europe/Berlin"

COLUMN_NAMES = {
    "Forecasted Load": "load_forecast_mw",
    "Solar": "solar_forecast_mw",
    "Wind Onshore": "wind_onshore_forecast_mw",
    "Wind Offshore": "wind_offshore_forecast_mw",
}


def get_client() -> EntsoePandasClient:
    """Create an ENTSO-E client with the API key from .env."""
    load_dotenv(ROOT / ".env")
    api_key = os.getenv("ENTSOE_API_KEY")
    if not api_key:
        raise RuntimeError("ENTSOE_API_KEY is missing. Add it to the .env file.")
    return EntsoePandasClient(api_key=api_key)


def fetch_range(client: EntsoePandasClient, start: pd.Timestamp, end: pd.Timestamp,
                country: str = "DE_LU") -> pd.DataFrame:
    """Load, wind and solar day-ahead forecasts from start (inclusive) to end (exclusive), in MW."""
    load = client.query_load_forecast(country, start=start, end=end)
    try:
        renewables = client.query_wind_and_solar_forecast(country, start=start, end=end)
    except NoMatchingDataError:     # published later than the load forecast (evening before delivery)
        renewables = pd.DataFrame(index=load.index)

    if isinstance(load, pd.Series):  # some library versions return a Series
        load = load.to_frame("Forecasted Load")
    df = pd.concat([load, renewables], axis=1).rename(columns=COLUMN_NAMES)
    df = df[[c for c in COLUMN_NAMES.values() if c in df.columns]]
    df.index = df.index.tz_convert(TZ)
    df.index.name = "period_start"
    return df[(df.index >= start) & (df.index < end)]


def fetch_month(client: EntsoePandasClient, month: pd.Period, country: str = "DE_LU") -> pd.DataFrame:
    """Load, wind and solar day-ahead forecasts for one calendar month, in MW."""
    start = pd.Timestamp(month.start_time, tz=TZ)
    end = pd.Timestamp((month + 1).start_time, tz=TZ)  # first moment of the next month
    return fetch_range(client, start, end, country)


def download_fundamentals(first_month: str, n_months: int = 12) -> pd.DataFrame:
    """Download several months, one at a time, with caching in data/raw/ (like the prices)."""
    client = get_client()
    monthly = []
    for month in pd.period_range(first_month, periods=n_months, freq="M"):
        path = RAW_DIR / f"fundamentals_de_lu_{month}.csv"
        if path.exists():
            print(f"{month}: already on disk")
            df = pd.read_csv(path, index_col="period_start")
            df.index = pd.to_datetime(df.index, utc=True).tz_convert(TZ)
        else:
            print(f"{month}: downloading ...")
            df = fetch_month(client, month)
            df.to_csv(path)
            time.sleep(1)  # be polite to the server
        monthly.append(df)

    data = pd.concat(monthly).sort_index()
    return data[~data.index.duplicated()]


def align_to_prices(fundamentals: pd.DataFrame, prices: pd.Series) -> pd.DataFrame:
    """Put the forecasts on the same 15-minute timestamps as the prices.

    If a series comes in hourly, each hourly value is repeated for its four
    quarter-hours. Residual load is computed after alignment.
    """
    aligned = fundamentals.reindex(prices.index.union(fundamentals.index)).sort_index()
    aligned = aligned.ffill(limit=3).reindex(prices.index)
    wind_solar = aligned.drop(columns="load_forecast_mw").sum(axis=1, min_count=1)
    aligned["residual_load_mw"] = aligned["load_forecast_mw"] - wind_solar
    aligned["price_eur_mwh"] = prices
    return aligned


if __name__ == "__main__":
    prices_path = PROCESSED_DIR / "day_ahead_de_lu_2025-12_to_2026-11.csv"
    prices = pd.read_csv(prices_path, index_col="period_start")["price_eur_mwh"]
    prices.index = pd.to_datetime(prices.index, utc=True).tz_convert(TZ)

    fundamentals = download_fundamentals("2025-12", n_months=12)
    data = align_to_prices(fundamentals, prices)

    out = PROCESSED_DIR / "market_data_de_lu_2025-12_to_2026-11.csv"
    data.to_csv(out)
    print(f"\nSaved {len(data)} rows to {out}")
    print("\nMissing values per column:")
    print(data.isna().sum())
    print("\nFirst sanity check, correlation between residual load and price:")
    print(f"{data['residual_load_mw'].corr(data['price_eur_mwh']):.2f}")

"""Download German day-ahead electricity prices from the Energy-Charts API.

Energy-Charts (Fraunhofer ISE) republishes official market data
(Bundesnetzagentur / SMARD) under a CC BY 4.0 licence. No API key is needed.
"""

import time
from pathlib import Path

import pandas as pd
import requests

API_URL = "https://api.energy-charts.info/price"
RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"


def fetch_day_ahead_prices(start: str, end: str, bzn: str = "DE-LU") -> pd.DataFrame:
    """Return day-ahead prices for one bidding zone between two dates.

    start, end: dates like "2026-11-01" (read in the zone's local time).
    bzn: bidding zone, "DE-LU" = Germany and Luxembourg.

    Result: a table with one row per delivery period, indexed by its
    start time in German local time, and one column "price_eur_mwh".
    """
    response = requests.get(
        API_URL, params={"bzn": bzn, "start": start, "end": end}, timeout=60
    )
    response.raise_for_status()  # stop with a clear error if the request failed
    payload = response.json()

    # The API returns two parallel lists: timestamps (seconds since 1970, UTC)
    # and the matching prices in EUR/MWh.
    timestamps = pd.to_datetime(payload["unix_seconds"], unit="s", utc=True)
    prices = pd.DataFrame(
        {"price_eur_mwh": payload["price"]},
        index=timestamps.tz_convert("Europe/Berlin"),
    )
    prices.index.name = "period_start"
    return prices


def save_prices(prices: pd.DataFrame, name: str) -> Path:
    """Save a price table as CSV in data/raw/ and return the file path."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    path = RAW_DIR / f"{name}.csv"
    prices.to_csv(path)
    return path


def download_year(first_month: str, n_months: int = 12, bzn: str = "DE-LU") -> pd.Series:
    """Download several months of prices, one month per request, and combine them.

    first_month: e.g. "2025-12" for a year starting in December 2025.
    Each month is saved to data/raw/ as its own CSV. Months that are already
    on disk are read from there instead of downloaded again (caching), so the
    script can be stopped and restarted without wasting requests.
    """
    months = pd.period_range(first_month, periods=n_months, freq="M")
    monthly = []
    for month in months:
        name = f"day_ahead_{bzn.lower().replace('-', '_')}_{month}"
        path = RAW_DIR / f"{name}.csv"
        if path.exists():
            print(f"{month}: already on disk")
            df = pd.read_csv(path, index_col="period_start")
            df.index = pd.to_datetime(df.index, utc=True).tz_convert("Europe/Berlin")
        else:
            start = month.start_time.strftime("%Y-%m-%d")
            end = month.end_time.strftime("%Y-%m-%d")
            print(f"{month}: downloading {start} to {end} ...")
            df = fetch_day_ahead_prices(start, end, bzn)
            save_prices(df, name)
            # The API allows about 2 requests per minute: wait before the next one.
            time.sleep(35)
        monthly.append(df)

    prices = pd.concat(monthly).sort_index()
    prices = prices[~prices.index.duplicated()]  # safety: drop any overlap between months
    return prices["price_eur_mwh"]


if __name__ == "__main__":
    # The last 12 complete months: December 2025 to November 2026.
    prices = download_year("2025-12", n_months=12)
    path = RAW_DIR.parent / "processed" / "day_ahead_de_lu_2025-12_to_2026-11.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(path)

    print(f"\nSaved {len(prices)} rows to {path}")
    steps = prices.index.to_series().diff().value_counts()
    print("Time steps between rows (should be 15 minutes, apart from clock changes):")
    print(steps.head())
    print(prices.describe())

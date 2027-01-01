"""Download weather forecasts (Open-Meteo) and actual wind and solar generation (ENTSO-E).

Weather forecasts are the inputs of the weather-based wind and solar forecast, actual
generation is what that forecast is trained and judged against.

Which weather forecast: for delivery day D the forecast uses the run of the ECMWF IFS
HRES model (9 km) started at 00:00 UTC on day D-1. That run is out early on
the morning of D-1, before the noon auction, so the backtest only uses
information a trader really had. Open-Meteo's Single Runs API serves these
archived runs individually, without an API key. The free tier has an hourly
request limit and counts each location separately, so a full year takes more
than one hour; the download waits whenever it hits the limit.

Weather points: 23 locations. Offshore points sit in the German North Sea and
Baltic wind farm areas. Onshore points cover the country, with more points in
the windy north (most onshore wind) and the sunny south (most solar).
"""

import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

from src.entsoe_loading import get_client

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
TZ = "Europe/Berlin"

SINGLE_RUNS_URL = "https://single-runs-api.open-meteo.com/v1/forecast"
WEATHER_MODEL = "ecmwf_ifs"
VARIABLES = ["wind_speed_100m", "shortwave_radiation"]   # m/s at 100 m height, W/m² (mean of preceding hour)

# name: (latitude, longitude, kind)
LOCATIONS = {
    "ns_borkum":         (53.95, 6.55, "offshore"),
    "ns_gode_wind":      (54.05, 7.05, "offshore"),
    "ns_west":           (54.40, 5.95, "offshore"),
    "ns_amrumbank":      (54.50, 7.80, "offshore"),
    "ns_north":          (55.15, 7.20, "offshore"),
    "baltic_west":       (54.97, 13.15, "offshore"),
    "baltic_east":       (54.80, 14.10, "offshore"),
    "schleswig_holstein": (54.30, 9.60, "onshore"),
    "east_frisia":       (53.40, 7.50, "onshore"),
    "elbe_weser":        (53.30, 9.00, "onshore"),
    "lower_saxony_south": (52.30, 9.80, "onshore"),
    "mecklenburg":       (53.80, 12.20, "onshore"),
    "brandenburg_north": (53.10, 13.80, "onshore"),
    "brandenburg_south": (51.80, 13.60, "onshore"),
    "saxony_anhalt":     (51.90, 11.60, "onshore"),
    "nrw":               (51.60, 7.90, "onshore"),
    "thuringia":         (50.90, 11.00, "onshore"),
    "saxony":            (51.00, 13.40, "onshore"),
    "rhineland_palatinate": (49.90, 7.40, "onshore"),
    "baden_wuerttemberg": (48.60, 9.20, "onshore"),
    "bavaria_north":     (49.60, 11.20, "onshore"),
    "bavaria_east":      (48.90, 12.90, "onshore"),
    "bavaria_south":     (48.20, 11.80, "onshore"),
}

GENERATION_COLUMNS = {
    "Solar": "solar_actual_mw",
    "Wind Onshore": "wind_onshore_actual_mw",
    "Wind Offshore": "wind_offshore_actual_mw",
}


def fetch_run(delivery_day: date, run: pd.Timestamp | None = None) -> pd.DataFrame:
    """Weather forecast for one delivery day, by default from the 00:00 UTC run of the day before.

    Returns one row per forecast hour (UTC, covering the delivery day plus two
    hours on each side) and one column per variable and location, named like
    "wind_speed_100m:ns_borkum". Raises RuntimeError if the run is not available.
    """
    if run is None:
        run = pd.Timestamp(delivery_day - timedelta(days=1)).tz_localize("UTC")
    names = list(LOCATIONS)
    params = {
        "latitude": ",".join(str(LOCATIONS[n][0]) for n in names),
        "longitude": ",".join(str(LOCATIONS[n][1]) for n in names),
        "hourly": ",".join(VARIABLES),
        "models": WEATHER_MODEL,
        "run": run.strftime("%Y-%m-%dT%H:%M"),
        "forecast_days": 3,
        "wind_speed_unit": "ms",
        "timezone": "GMT",
        "timeformat": "unixtime",
    }
    for attempt in range(15):
        response = requests.get(SINGLE_RUNS_URL, params=params, timeout=60)
        if response.status_code != 429:           # 429 = request limit reached: wait and retry
            break
        print(" [request limit reached, waiting 5 min]", end="", flush=True)
        time.sleep(300)
    if not response.ok:
        raise RuntimeError(f"Open-Meteo error {response.status_code} for {delivery_day}: {response.text[:300]}")
    payload = response.json()
    if isinstance(payload, dict):                  # one location returns an object, several a list
        payload = [payload]

    columns = {}
    for name, point in zip(names, payload):
        hourly = point["hourly"]
        valid_time = pd.to_datetime(hourly["time"], unit="s", utc=True)
        for var in VARIABLES:
            columns[f"{var}:{name}"] = pd.Series(hourly[var], index=valid_time, dtype=float)
    df = pd.DataFrame(columns)

    # Keep the delivery day (in German time) plus two hours on each side for interpolation.
    day_start = pd.Timestamp(delivery_day).tz_localize(TZ).tz_convert("UTC")
    day_end = pd.Timestamp(delivery_day + timedelta(days=1)).tz_localize(TZ).tz_convert("UTC")
    df = df[(df.index >= day_start - pd.Timedelta(hours=2)) & (df.index <= day_end + pd.Timedelta(hours=2))]
    df.index.name = "valid_time"
    if df.empty or df.isna().any().any() or df.index.min() > day_start or df.index.max() < day_end:
        raise RuntimeError(f"Open-Meteo run {run:%Y-%m-%d %H:%M} UTC incomplete for {delivery_day}")
    df.insert(0, "delivery_day", delivery_day.isoformat())
    df.insert(1, "run", run.isoformat())
    return df


def download_weather(first_month: str, n_months: int = 12) -> pd.DataFrame:
    """Weather forecasts for every delivery day of several months, cached per month in data/raw/."""
    monthly = []
    for month in pd.period_range(first_month, periods=n_months, freq="M"):
        path = RAW_DIR / f"weather_{WEATHER_MODEL}_{month}.csv"
        if path.exists():
            print(f"{month}: already on disk")
        else:
            print(f"{month}: downloading ", end="", flush=True)
            days = pd.date_range(month.start_time, month.end_time, freq="D").date
            runs = []
            for day in days:
                runs.append(fetch_run(day))
                print(".", end="", flush=True)
                time.sleep(0.5)                    # be polite to the free API
            pd.concat(runs).to_csv(path)
            print(" done")
        monthly.append(read_weather(path))
    return pd.concat(monthly)


def read_weather(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col="valid_time")
    df.index = pd.to_datetime(df.index, utc=True)
    return df


def fetch_generation_month(client, month: pd.Period, country: str = "DE_LU") -> pd.DataFrame:
    """Actual solar, wind onshore and wind offshore generation for one month, in MW."""
    start = pd.Timestamp(month.start_time, tz=TZ)
    end = pd.Timestamp((month + 1).start_time, tz=TZ)
    return fetch_generation(client, start, end, country)


def fetch_generation(client, start: pd.Timestamp, end: pd.Timestamp, country: str = "DE_LU") -> pd.DataFrame:
    """Actual solar, wind onshore and wind offshore generation from start (inclusive) to end (exclusive), in MW."""
    df = client.query_generation(country, start=start, end=end)
    if isinstance(df.columns, pd.MultiIndex):      # (type, "Actual Aggregated" / "Actual Consumption")
        df = df.xs("Actual Aggregated", axis=1, level=-1)
    # A type ENTSO-E has not published yet stays missing (NaN), never zero.
    df = df.reindex(columns=list(GENERATION_COLUMNS)).rename(columns=GENERATION_COLUMNS)
    df.index = df.index.tz_convert(TZ)
    df.index.name = "period_start"
    return df[(df.index >= start) & (df.index < end)]


def download_generation(first_month: str, n_months: int = 12) -> pd.DataFrame:
    """Actual generation for several months, cached per month in data/raw/."""
    client = None
    monthly = []
    for month in pd.period_range(first_month, periods=n_months, freq="M"):
        path = RAW_DIR / f"generation_de_lu_{month}.csv"
        if path.exists():
            print(f"{month}: already on disk")
        else:
            print(f"{month}: downloading ...")
            client = client or get_client()
            fetch_generation_month(client, month).to_csv(path)
            time.sleep(1)
        df = pd.read_csv(path, index_col="period_start")
        df.index = pd.to_datetime(df.index, utc=True).tz_convert(TZ)
        monthly.append(df)
    data = pd.concat(monthly).sort_index()
    return data[~data.index.duplicated()]


def load_cached() -> tuple[pd.DataFrame, pd.DataFrame]:
    """All downloaded weather forecasts and actual generation, read from data/raw/."""
    weather = pd.concat(read_weather(p) for p in sorted(RAW_DIR.glob(f"weather_{WEATHER_MODEL}_*.csv")))
    generation = pd.concat(pd.read_csv(p, index_col="period_start")
                           for p in sorted(RAW_DIR.glob("generation_de_lu_*.csv")))
    generation.index = pd.to_datetime(generation.index, utc=True).tz_convert(TZ)
    return weather, generation.sort_index()


if __name__ == "__main__":
    print("Actual generation (ENTSO-E):")
    generation = download_generation("2025-12", n_months=12)
    print(generation.describe().round(0), "\n")

    print("Weather forecasts (Open-Meteo, one request per delivery day):")
    weather = download_weather("2025-12", n_months=12)
    print(f"\n{weather['delivery_day'].nunique()} delivery days, {weather.shape[1] - 2} weather columns")
    print("Missing values:", int(weather.isna().sum().sum()))

"""Daily live paper trading of the battery in the German day-ahead market.

Run once per morning (GitHub Actions does this automatically):

1. Update the histories: prices and load forecasts, weather forecasts, and
   actual wind and solar generation.
2. Settle every past day that has bids: compute the profit at the actual
   clearing prices, plus two benchmarks (naive "yesterday" forecast and
   perfect foresight), and append it to the ledger.
3. Forecast tomorrow in two steps, as in notebook 06: wind and solar from
   this morning's weather forecast (generation model), then prices from the
   resulting residual load (linear price model). Optimise the battery on the
   price forecast and save the bids, timestamped, before the auction closes
   at 12:00. If inputs are missing in time, fall back to the naive forecast
   and record that.
4. Redraw the charts and the live section of the README.

All results live in the live/ folder and are committed to the repository, so
every bid is on record before its outcome is known.
"""

import time
import traceback
from datetime import date, datetime, timedelta
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw charts without a screen (needed on GitHub's servers)
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from entsoe.exceptions import NoMatchingDataError
from sklearn.linear_model import LinearRegression

from src.battery import Battery, add_money, optimise_day
from src.data_loading import fetch_day_ahead_prices
from src.entsoe_loading import fetch_range, get_client
from src.generation_model import walk_forward_generation, weather_features
from src.price_model import build_features
from src.weather_loading import fetch_generation, fetch_run, read_weather

TZ = "Europe/Berlin"
ROOT = Path(__file__).resolve().parent.parent
LIVE = ROOT / "live"
HISTORY = LIVE / "market_history.csv"            # prices and ENTSO-E forecasts
WEATHER_HISTORY = LIVE / "weather_history.csv"    # one weather run per delivery day
GENERATION_HISTORY = LIVE / "generation_history.csv"   # actual wind and solar output
BIDS = LIVE / "bids"
LEDGER = LIVE / "ledger.csv"
FIGURES = LIVE / "figures"
README = ROOT / "README.md"

BID_DEADLINE = (11, 30)      # stop trying to bid after 11:30, half an hour before gate closure
RETRY_MINUTES = 10           # wait between attempts if tomorrow's forecasts are not yet published
FUNDAMENTALS = ["load_forecast_mw", "solar_forecast_mw",
                "wind_onshore_forecast_mw", "wind_offshore_forecast_mw"]
GENERATION_START = date(2025, 12, 8)   # first day of the generation model's walk-forward, as in notebook 06


# ---------- helpers ----------

def now_berlin() -> datetime:
    return pd.Timestamp.now(tz=TZ).to_pydatetime()


def quarter_hours(first_day: date, last_day: date) -> pd.DatetimeIndex:
    """All 15-minute periods from first_day to last_day (both included), in German time."""
    return pd.date_range(pd.Timestamp(first_day, tz=TZ), pd.Timestamp(last_day + timedelta(days=1), tz=TZ),
                         freq="15min", inclusive="left", name="period_start")


def read_csv_berlin(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col="period_start")
    df.index = pd.to_datetime(df.index, utc=True).tz_convert(TZ)
    return df


def fetch_fundamentals(first_day: date, last_day: date) -> pd.DataFrame:
    """ENTSO-E day-ahead forecasts on the 15-minute grid.

    Only the load forecast is required: it is published before the auction
    and used for trading. The grid operators' wind and solar forecasts come
    in the evening, too late to trade on; they are kept as a benchmark when
    available. Their residual load is stored as residual_load_mw.
    """
    idx = quarter_hours(first_day, last_day)
    try:
        raw = fetch_range(get_client(), idx[0], idx[-1] + pd.Timedelta(minutes=15))
    except NoMatchingDataError:
        raise NoMatchingDataError("load forecast not published yet")
    df = raw.reindex(idx.union(raw.index)).sort_index().ffill(limit=3).reindex(idx)
    df = df.reindex(columns=FUNDAMENTALS)
    missing = df["load_forecast_mw"].isna().sum()
    if missing:
        raise NoMatchingDataError(f"load forecast incomplete ({missing} of {len(df)} quarter-hours missing)")
    df["residual_load_mw"] = df["load_forecast_mw"] - df[FUNDAMENTALS[1:]].sum(axis=1, min_count=3)
    return df


# ---------- 1. market history ----------

def fetch_prices(first_day: date, last_day: date) -> pd.Series:
    """Day-ahead prices from Energy-Charts, with ENTSO-E as a backup source."""
    try:
        return fetch_day_ahead_prices(first_day.isoformat(), last_day.isoformat())["price_eur_mwh"]
    except Exception as error:
        print(f"Energy-Charts not reachable ({type(error).__name__}): using ENTSO-E prices instead")
    idx = quarter_hours(first_day, last_day)
    prices = get_client().query_day_ahead_prices("DE_LU", start=idx[0], end=idx[-1] + pd.Timedelta(minutes=15))
    return prices[(prices.index >= idx[0]) & (prices.index <= idx[-1])].rename("price_eur_mwh")


def update_history(through: date) -> pd.DataFrame:
    """Append any missing days up to `through` (prices and forecasts) to the history file."""
    history = read_csv_berlin(HISTORY)
    first_missing = history.index[-1].date() + timedelta(days=1)
    day = first_missing
    while day <= through:
        chunk_end = min(day + timedelta(days=27), through)   # at most four weeks per request
        prices = fetch_prices(day, chunk_end)
        try:
            chunk = fetch_fundamentals(day, chunk_end)
        except NoMatchingDataError as reason:
            # The forecasts for past days only serve as training data: a gap costs
            # a few training rows, so it must not stop settlement and bidding.
            print(f"ENTSO-E forecasts for {day} to {chunk_end} missing ({reason}): stored as gaps")
            chunk = pd.DataFrame(index=quarter_hours(day, chunk_end), columns=FUNDAMENTALS + ["residual_load_mw"],
                                 dtype=float)
        chunk["price_eur_mwh"] = prices.reindex(chunk.index)
        history = pd.concat([history, chunk[history.columns]])
        print(f"History: added {day} to {chunk_end}")
        day = chunk_end + timedelta(days=1)
        if day <= through:
            time.sleep(35)  # Energy-Charts allows about 2 requests per minute
    history.round(2).to_csv(HISTORY)
    return history


def update_weather_history(through: date) -> pd.DataFrame:
    """Add the weather run of every missing delivery day up to `through` (00:00 UTC run of the day before)."""
    weather = read_weather(WEATHER_HISTORY)
    day = date.fromisoformat(weather["delivery_day"].iloc[-1]) + timedelta(days=1)
    added = []
    while day <= through:
        try:
            added.append(fetch_run(day))
        except Exception as error:   # a missing past day only costs one day of training data
            print(f"Weather for {day} not added: {error}")
            break
        day += timedelta(days=1)
        time.sleep(0.5)
    if added:
        weather = pd.concat([weather, *added])
        weather.to_csv(WEATHER_HISTORY)
        print(f"Weather history: added {added[0]['delivery_day'].iloc[0]} to {added[-1]['delivery_day'].iloc[0]}")
    return weather


def update_generation_history(through: date) -> pd.DataFrame:
    """Add actual wind and solar generation up to the end of `through`.

    Only quarter-hours with all three types published are stored, so gaps at
    ENTSO-E stay gaps and are filled by a later run. The last three stored days
    are fetched again, in case they were incomplete when first downloaded.
    """
    generation = read_csv_berlin(GENERATION_HISTORY)
    first = min(generation.index[-1].date(), through - timedelta(days=2))   # last stored day may be partial
    try:
        new = fetch_generation(get_client(), pd.Timestamp(first, tz=TZ), pd.Timestamp(through + timedelta(days=1), tz=TZ))
    except Exception as error:      # stale training data is better than no trading
        print(f"Actual generation not updated: {error}")
        return generation
    new = new.dropna()
    generation = pd.concat([generation[generation.index.date < first], new]).sort_index()
    generation.round(1).to_csv(GENERATION_HISTORY)
    last = generation.index[-1].date()
    print(f"Generation history: complete up to {last}" + (f" (ENTSO-E has not published {last + timedelta(days=1)} onwards yet)" if last < through else ""))
    return generation


# ---------- 2. settlement ----------

def settle(day: date, history: pd.DataFrame, battery: Battery) -> dict:
    """Profit of the recorded bids for `day`, plus the two benchmarks, at actual prices.

    If no bids exist for `day` (the pipeline did not run in time), the strategy
    did not trade: its profit is zero, and the day is recorded as such.
    """
    actual = history.loc[str(day), "price_eur_mwh"]
    path = BIDS / f"{day}.csv"

    if path.exists():
        bids = read_csv_berlin(path)
        strategy = bids[["charge_mw", "discharge_mw"]].copy()
        strategy["price_eur_mwh"] = actual.reindex(strategy.index).values
        profit_strategy = add_money(strategy, battery)["profit_eur"].sum()
        mode, bid_time = bids["mode"].iloc[0], bids["created_at"].iloc[0]
    else:
        profit_strategy, mode, bid_time = 0.0, "no trade (pipeline did not run)", ""

    # Naive benchmark: plan with yesterday's prices at the same clock time.
    naive = optimise_day(naive_prices(history, day), battery)
    naive["price_eur_mwh"] = actual.values
    naive = add_money(naive, battery)

    perfect = optimise_day(actual, battery)

    return {
        "date": day.isoformat(),
        "forecast": mode,
        "bid_time": bid_time,
        "profit_strategy": round(profit_strategy, 2),
        "profit_naive": round(naive["profit_eur"].sum(), 2),
        "profit_perfect": round(perfect["profit_eur"].sum(), 2),
    }


def settle_open_days(history: pd.DataFrame, battery: Battery) -> pd.DataFrame:
    """Settle every delivery day since the first bids whose prices are known.

    Days without bids in between are settled too, as "no trade", so that a
    pipeline failure shows up in the record instead of silently disappearing.
    """
    ledger = pd.read_csv(LEDGER) if LEDGER.exists() else pd.DataFrame(columns=["date"])
    bid_days = sorted(date.fromisoformat(p.stem) for p in BIDS.glob("*.csv"))
    if not bid_days:
        return ledger
    last_price_day = history["price_eur_mwh"].dropna().index[-1].date()
    day = bid_days[0]
    while day <= last_price_day:
        if day.isoformat() not in set(ledger["date"]):
            ledger = pd.concat([ledger, pd.DataFrame([settle(day, history, battery)])], ignore_index=True)
            print(f"Settled {day}")
        day += timedelta(days=1)
    ledger.to_csv(LEDGER, index=False)
    return ledger


# ---------- 3. forecast and bids ----------

def fetch_tomorrow_weather(day: date) -> tuple[pd.DataFrame, str]:
    """This morning's weather forecast for `day`: the 00:00 UTC run, or the previous run if it is not out yet."""
    run_00 = pd.Timestamp(day - timedelta(days=1)).tz_localize("UTC")
    for run in [run_00, run_00 - pd.Timedelta(hours=6)]:
        try:
            return fetch_run(day, run), f"weather model (run {run:%H:%M} UTC)"
        except Exception as error:
            print(f"Weather run {run:%Y-%m-%d %H:%M} UTC not available: {error}")
    raise NoMatchingDataError("no recent weather run available")


def own_residual_load(history, load, weather, generation) -> pd.Series:
    """Residual load = ENTSO-E load forecast - weather-based wind and solar forecast (notebook 06).

    Computed for every day in the history and for tomorrow, walk-forward, so
    the price model is trained on the same kind of input it trades on.
    """
    idx = history.index.union(load.index)
    features = weather_features(weather, idx)
    renewables, _ = walk_forward_generation(features, generation, first_day=GENERATION_START)
    load_all = pd.concat([history["load_forecast_mw"], load["load_forecast_mw"]])
    return load_all - renewables.sum(axis=1).reindex(idx)


def forecast_prices(history: pd.DataFrame, day: date, fundamentals: pd.DataFrame) -> pd.Series:
    """Linear model (notebook 04): fit on all history, predict the quarter-hours of `day`."""
    data = pd.concat([history, fundamentals.assign(price_eur_mwh=float("nan"))])
    X = build_features(data)
    y = data["price_eur_mwh"]
    train = X.notna().all(axis=1) & y.notna()
    model = LinearRegression().fit(X[train], y[train])
    target = X.index.date == day
    return pd.Series(model.predict(X[target]), index=X.index[target])


def naive_prices(history: pd.DataFrame, day: date) -> pd.Series:
    previous = history.loc[str(day - timedelta(days=1)), "price_eur_mwh"]
    idx = quarter_hours(day, day)
    by_clock = pd.Series(previous.values, index=previous.index.strftime("%H:%M"))
    by_clock = by_clock[~by_clock.index.duplicated()]
    return pd.Series(by_clock.reindex(idx.strftime("%H:%M")).ffill().bfill().values, index=idx)


def place_bids(history, weather, generation, day: date, battery: Battery, now=now_berlin) -> None:
    """Forecast `day`, optimise the battery and save the bids. Falls back to naive if inputs are late."""
    bid_day = day - timedelta(days=1)
    deadline = pd.Timestamp(datetime(bid_day.year, bid_day.month, bid_day.day, *BID_DEADLINE)).tz_localize(TZ)

    while True:
        try:
            load = fetch_fundamentals(day, day)
            weather_day, mode = fetch_tomorrow_weather(day)
            break
        except Exception as reason:     # not yet published, or a network problem: retry
            print(f"{now():%H:%M} inputs for {day} not available: {reason}")
            if now() + timedelta(minutes=RETRY_MINUTES) > deadline:
                load = None
                print("Inputs not available in time: using naive fallback")
                break
            print(f"Retrying in {RETRY_MINUTES} min")
            time.sleep(RETRY_MINUTES * 60)

    forecast = None
    if load is not None:
        try:
            weather = pd.concat([weather, weather_day])
            residual = own_residual_load(history, load, weather, generation)
            own_history = history.assign(residual_load_mw=residual.reindex(history.index))
            tomorrow = load.assign(residual_load_mw=residual.reindex(load.index))
            forecast = forecast_prices(own_history, day, tomorrow)
            weather.to_csv(WEATHER_HISTORY)      # keep the run that was traded on
        except Exception:
            traceback.print_exc()
            print("Forecast failed: using naive fallback")
    if forecast is None:
        forecast, mode = naive_prices(history, day), "naive fallback"

    schedule = optimise_day(forecast, battery)
    bids = pd.DataFrame({
        "forecast_eur_mwh": forecast.round(2),
        "charge_mw": schedule["charge_mw"].round(4),
        "discharge_mw": schedule["discharge_mw"].round(4),
        "soc_mwh": schedule["soc_mwh"].round(4),
        "mode": mode,
        "created_at": now().isoformat(timespec="seconds"),
    })
    bids.to_csv(BIDS / f"{day}.csv")
    print(f"Bids for {day} saved ({mode})")


# ---------- 4. report ----------

def draw_charts(ledger: pd.DataFrame, history: pd.DataFrame) -> None:
    FIGURES.mkdir(exist_ok=True)
    days = pd.to_datetime(ledger["date"])

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(days, ledger["profit_perfect"].cumsum(), color="grey", linestyle="--", label="perfect foresight (upper bound)")
    ax.plot(days, ledger["profit_strategy"].cumsum(), linewidth=2.5, label="strategy (linear forecast)")
    ax.set_ylabel("Cumulative profit (EUR)")
    ax.set_title("Live paper trading: 1 MW / 2 MWh battery, German day-ahead market")
    locator = mdates.AutoDateLocator()
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "cumulative_pnl.png", dpi=150)
    plt.close(fig)

    traded = [d for d in ledger["date"] if (BIDS / f"{d}.csv").exists()]
    if not traded:
        return
    last = traded[-1]                       # most recent day that actually traded
    bids = read_csv_berlin(BIDS / f"{last}.csv")
    actual = history.loc[last, "price_eur_mwh"]
    hours = bids.index.hour + bids.index.minute / 60
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True)
    axes[0].step(hours, bids["forecast_eur_mwh"], where="post", label="forecast (made before the auction)")
    axes[0].step(hours, actual.reindex(bids.index), where="post", color="black", label="actual clearing price")
    axes[0].set_ylabel("EUR/MWh")
    axes[0].legend()
    profit = ledger.loc[ledger["date"] == last, "profit_strategy"].iloc[0]
    axes[0].set_title(f"Latest traded day, {last}: profit {profit:.0f} EUR")
    net = bids["discharge_mw"] - bids["charge_mw"]
    axes[1].bar(hours, net, width=0.25, align="edge", color=["tab:green" if v > 0 else "tab:red" for v in net])
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_ylabel("MW (+ sell / - buy)")
    axes[1].set_xlabel("Hour of day")
    axes[1].set_xticks(range(0, 25, 2))
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "latest_day.png", dpi=150)
    plt.close(fig)


def live_section(ledger: pd.DataFrame, now: datetime) -> str:
    if ledger.empty:
        return ("**Live paper trading starts with the first settled day.** "
                "Bids for the next delivery day are already on record in `live/bids/`.")
    # Strategy quality is judged on the days the pipeline actually traded;
    # days it did not run are counted separately as uptime.
    traded = ledger[~ledger["forecast"].str.startswith("no trade")]
    capture = traded["profit_strategy"].sum() / traded["profit_perfect"].sum()
    last7 = ledger.tail(7).iloc[::-1]
    rows = "\n".join(
        f"| {r.date} | {r.profit_strategy:,.0f} | {r.profit_perfect:,.0f} | {r.forecast} |"
        for r in last7.itertuples()
    )
    return f"""**Live since {ledger['date'].iloc[0]}**, capture rate **{capture:.0%}** on {len(traded)} traded days, \
pipeline uptime {len(traded)}/{len(ledger)} days

![Cumulative profit](live/figures/cumulative_pnl.png)

![Latest traded day](live/figures/latest_day.png)

| Delivery day | Strategy (EUR) | Perfect foresight (EUR) | Forecast used |
|---|---|---|---|
{rows}

<sub>Paper trading of a simulated battery: bids are generated and committed before the 12:00 auction closes, \
then settled at actual clearing prices. Last update: {now:%Y-%m-%d %H:%M} (German time).</sub>"""


def update_readme(section: str) -> None:
    text = README.read_text()
    start, end = "<!-- LIVE START -->", "<!-- LIVE END -->"
    before, rest = text.split(start, 1)
    _, after = rest.split(end, 1)
    README.write_text(f"{before}{start}\n{section}\n{end}{after}")


# ---------- main ----------

def main(now=now_berlin) -> None:
    battery = Battery()
    today = now().date()
    tomorrow = today + timedelta(days=1)
    BIDS.mkdir(parents=True, exist_ok=True)

    history = update_history(through=today)
    weather = update_weather_history(through=today)
    generation = update_generation_history(through=today - timedelta(days=1))
    ledger = settle_open_days(history, battery)

    if (BIDS / f"{tomorrow}.csv").exists():
        print(f"Bids for {tomorrow} already on record")
    elif (now().hour, now().minute) >= BID_DEADLINE:
        print(f"Too late to bid for {tomorrow} (after {BID_DEADLINE[0]}:{BID_DEADLINE[1]:02d}): no trade")
    else:
        place_bids(history, weather, generation, tomorrow, battery, now)

    if not ledger.empty:
        draw_charts(ledger, history)
    update_readme(live_section(ledger, now()))


if __name__ == "__main__":
    main()

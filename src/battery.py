"""A battery that trades in the day-ahead market.

The battery is modelled as a *price taker*: it is small compared with the
market, so its own bids do not move the price. Each day it decides, for every
15-minute period, how much to charge and discharge so that its profit is as
large as possible. This is a mixed-integer linear program (MILP), solved with PuLP.

Realistic features:
- losses on charging and discharging (round-trip efficiency)
- usable capacity between a minimum and maximum state of charge
- a degradation cost for every MWh discharged, so it only cycles when the
  spread pays for the wear
- a trading fee for every MWh bought or sold
- each day starts and ends at the same state of charge (half full by default),
  so the battery can hold energy overnight without emptying it at the cost of
  the next day
"""

from dataclasses import dataclass
from typing import Optional

import pandas as pd
import pulp

DT = 0.25  # hours per period (15 minutes)


@dataclass
class Battery:
    power_mw: float = 1.0               # max charge or discharge rate
    capacity_mwh: float = 2.0           # nameplate energy capacity
    round_trip_eff: float = 0.88        # share of energy you get back after a full cycle
    soc_min_frac: float = 0.05          # lowest allowed state of charge (share of capacity)
    soc_max_frac: float = 0.95          # highest allowed state of charge (share of capacity)
    soc_daily_frac: float = 0.5         # state of charge at the start and end of every day
    degradation_eur_mwh: float = 20.0   # wear cost per MWh discharged (assumption)
    fee_eur_mwh: float = 0.1            # exchange fee per MWh bought or sold (assumption)
    max_cycles_per_day: Optional[float] = None  # optional hard limit; None = no limit

    @property
    def one_way_eff(self) -> float:
        # Losses are split evenly between charging and discharging.
        return self.round_trip_eff ** 0.5


def optimise_day(prices: pd.Series, battery: Battery) -> pd.DataFrame:
    """Best schedule for one day, given the prices it is planned with.

    prices: prices in EUR/MWh, one value per 15-minute period.
    Returns one row per period with charge, discharge, state of charge,
    market revenue, costs and profit.
    """
    periods = range(len(prices))
    # Note: p holds the prices the schedule is planned with. With actual clearing
    # prices (perfect foresight), the result is an upper bound.
    p = prices.values
    eff = battery.one_way_eff
    soc_min = battery.soc_min_frac * battery.capacity_mwh
    soc_max = battery.soc_max_frac * battery.capacity_mwh
    soc_daily = battery.soc_daily_frac * battery.capacity_mwh

    model = pulp.LpProblem("battery_day", pulp.LpMaximize)

    # Decision variables: power drawn from / fed into the grid in each period (MW).
    # One variable per period, each with a lower and an upper bound.
    charge = [pulp.LpVariable(f"charge_{t}", lowBound=0, upBound=battery.power_mw) for t in periods]
    discharge = [pulp.LpVariable(f"discharge_{t}", lowBound=0, upBound=battery.power_mw) for t in periods]
    # Energy stored at the end of each period (MWh), within the usable range.
    soc = [pulp.LpVariable(f"soc_{t}", lowBound=soc_min, upBound=soc_max) for t in periods]
    # Yes/no variable per period: 1 = may charge, 0 = may discharge. A real battery
    # cannot do both at once; without this, the optimiser could "burn" energy
    # through losses during negative prices by charging and discharging together.
    is_charging = [pulp.LpVariable(f"is_charging_{t}", cat="Binary") for t in periods]

    # Objective: market revenue minus wear and trading costs.
    model += pulp.lpSum(
        p[t] * (discharge[t] - charge[t]) * DT
        - battery.degradation_eur_mwh * discharge[t] * DT
        - battery.fee_eur_mwh * (charge[t] + discharge[t]) * DT
        for t in periods
    )

    for t in periods:
        previous = soc_daily if t == 0 else soc[t - 1]
        # Energy balance: losses on the way in and on the way out.
        model += soc[t] == previous + eff * charge[t] * DT - discharge[t] * DT / eff
        model += charge[t] <= battery.power_mw * is_charging[t]
        model += discharge[t] <= battery.power_mw * (1 - is_charging[t])

    # End the day where it started, so one day cannot borrow energy from the next.
    model += soc[len(prices) - 1] == soc_daily

    if battery.max_cycles_per_day is not None:
        model += pulp.lpSum(charge[t] * DT for t in periods) <= (
            battery.max_cycles_per_day * battery.capacity_mwh
        )

    model.solve(pulp.PULP_CBC_CMD(msg=False))

    schedule = pd.DataFrame(
        {
            "price_eur_mwh": p,
            "charge_mw": [charge[t].value() for t in periods],
            "discharge_mw": [discharge[t].value() for t in periods],
            "soc_mwh": [soc[t].value() for t in periods],
        },
        index=prices.index,
    )
    return add_money(schedule, battery)


def add_money(schedule: pd.DataFrame, battery: Battery) -> pd.DataFrame:
    """Add revenue, costs and profit columns, using the prices in the schedule."""
    schedule["revenue_eur"] = (
        schedule["price_eur_mwh"] * (schedule["discharge_mw"] - schedule["charge_mw"]) * DT
    )
    schedule["costs_eur"] = (
        battery.degradation_eur_mwh * schedule["discharge_mw"] * DT
        + battery.fee_eur_mwh * (schedule["charge_mw"] + schedule["discharge_mw"]) * DT
    )
    schedule["profit_eur"] = schedule["revenue_eur"] - schedule["costs_eur"]
    return schedule


def backtest(prices: pd.Series, battery: Battery) -> pd.DataFrame:
    """Run optimise_day for every day in the price series and stack the results."""
    days = [optimise_day(day, battery) for _, day in prices.groupby(prices.index.date)]
    return pd.concat(days)


def backtest_with_forecast(actual: pd.Series, forecast: pd.Series, battery: Battery) -> pd.DataFrame:
    """Plan each day with the forecast, then settle the plan at the actual prices.

    This mimics reality: the bids are decided before the auction (forecast),
    but money changes hands at the prices the auction actually sets (actual).
    Days without a forecast are skipped.
    """
    days = []
    for date, fc_day in forecast.groupby(forecast.index.date):
        if fc_day.isna().any():
            continue
        schedule = optimise_day(fc_day, battery)            # decided on forecast prices
        schedule["forecast_eur_mwh"] = fc_day.values
        schedule["price_eur_mwh"] = actual.loc[fc_day.index].values  # what the auction really paid
        days.append(add_money(schedule, battery))
    return pd.concat(days)


if __name__ == "__main__":
    from pathlib import Path

    data = (Path(__file__).resolve().parent.parent / "data" / "processed"
            / "day_ahead_de_lu_2025-12_to_2026-11.csv")
    prices = pd.read_csv(data, index_col="period_start")["price_eur_mwh"]
    prices.index = pd.to_datetime(prices.index, utc=True).tz_convert("Europe/Berlin")

    battery = Battery()
    result = backtest(prices, battery)

    daily = result[["revenue_eur", "costs_eur", "profit_eur"]].groupby(result.index.date).sum()
    discharged = result["discharge_mw"].sum() * DT
    print(battery)
    print(f"Revenue: {daily['revenue_eur'].sum():,.0f} EUR, costs: {daily['costs_eur'].sum():,.0f} EUR")
    print(f"Profit (perfect foresight, 12 months): {daily['profit_eur'].sum():,.0f} EUR")
    print(f"Full cycles per day on average: {discharged / battery.capacity_mwh / len(daily):.2f}")
    print(f"Days without trading: {(daily['revenue_eur'].abs() < 1).sum()}")

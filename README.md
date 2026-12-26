# Battery Trading in the German Day-Ahead Market

**How much can a battery earn trading in the German day-ahead market, and how much of that depends on forecasting?**

This project models a 1 MW / 2 MWh battery trading in the German day-ahead auction, compares forecasting strategies in a walk-forward backtest, and **forward-tests the best one live**: every morning, bids are generated and committed before the auction closes, then settled at the actual clearing prices.

## Live paper trading

<!-- LIVE START -->
**Live since 2026-12-20** · capture rate **71%** on 5 traded days · pipeline uptime 5/7 days

![Cumulative profit](live/figures/cumulative_pnl.png)

![Latest traded day](live/figures/latest_day.png)

| Delivery day | Strategy (EUR) | Naive (EUR) | Perfect foresight (EUR) | Forecast used |
|---|---|---|---|---|
| 2026-12-26 | 58 | -12 | 72 | weather model (run 00:00 UTC) |
| 2026-12-25 | 10 | 10 | 19 | weather model (run 00:00 UTC) |
| 2026-12-24 | 68 | -105 | 104 | weather model (run 00:00 UTC) |
| 2026-12-23 | 0 | 15 | 94 | no trade (pipeline did not run) |
| 2026-12-22 | 0 | 20 | 40 | no trade (pipeline did not run) |
| 2026-12-21 | 44 | 44 | 51 | naive fallback |
| 2026-12-20 | 23 | 23 | 38 | naive fallback |

<sub>Paper trading of a simulated battery: bids are generated and committed before the 12:00 auction closes, then settled at actual clearing prices. Last update: 2026-12-26 10:03 (German time).</sub>
<!-- LIVE END -->

## How the day-ahead market works

Every day around 12:00, a single auction sets the electricity price for each 15-minute period of the following day. Power plants offer roughly at their marginal cost, sorted from cheap to expensive (the **merit order**), and the most expensive plant still needed sets the price for everyone. Wind and solar have almost no marginal cost, so what matters for the price is the **residual load**: demand minus wind and solar, the part conventional plants must cover. Low residual load (sunny, windy, weekends) means cheap or even negative prices; high residual load (calm winter evenings) means expensive gas plants set the price.

A battery earns from the **spread**: it charges when power is cheap and discharges when it is expensive. But it has to submit its bids **before** the auction clears, so it trades on a forecast.

## Backtest results

Walk-forward backtest, March to November 2026, same battery for all strategies. **Capture rate** = profit as a share of what perfect foresight would have earned.

| Forecast                                                                  | Capture rate |
| ------------------------------------------------------------------------- | ------------ |
| Perfect foresight (upper bound)                                           | 100%         |
| **Linear model, own weather-based wind and solar forecast** (used live)   | **88%**      |
| Linear model, grid operators' wind and solar forecast (published too late) | 89%          |
| Naive: same as yesterday                                                  | 80%          |
| Naive: same as last week                                                  | 81%          |

![Forecast vs actual](figures/04_forecast_week.png)

**Model choice.** A gradient boosting model had a lower forecast error but traded worse on the test period (July to November): prices rose steadily into the autumn, and tree-based models cannot extrapolate beyond the price levels they were trained on. A few mistimed peak days cost more than its small accuracy gains elsewhere. The simpler linear model went live, following a decision rule set before the comparison ([notebook 05](notebooks/05_gradient_boosting.ipynb)).

## How it works

```mermaid
%%{init: {"flowchart": {"curve": "step"}}}%%
flowchart LR
    W["Weather forecast<br/>ECMWF via Open-Meteo"] --> R["Wind and solar forecast<br/>power curves, refitted daily"]
    R --> C["Price forecast<br/>linear model, refitted daily"]
    A["Load forecast<br/>ENTSO-E"] --> C
    B["Day-ahead prices<br/>Energy-Charts history"] --> C
    C --> D["Battery optimisation<br/>MILP, 15-min periods"]
    D --> E["Bids committed<br/>before 12:00"]
    E --> F["Settlement at<br/>actual clearing prices"]
    F --> G["Profit and live tracker"]
```

**Battery model** (`src/battery.py`): 1 MW / 2 MWh, 88% round-trip efficiency, usable range 5 to 95%, degradation cost 20 €/MWh discharged, exchange fee 0.10 €/MWh traded, no simultaneous charging and discharging, and an end-of-day state-of-charge target of 50%. Formulated as a mixed-integer linear program and solved per day.

**Wind and solar forecast** (`src/generation_model.py`): the grid operators' own wind and solar forecasts are published around 18:00, after the auction, so the pipeline makes its own. Forecast wind speeds and solar irradiance at 23 locations (ECMWF weather model, run of 00:00 UTC) go through turbine power curves and a non-negative regression that learns each location's effective capacity ([notebook 06](notebooks/06_weather_forecast.ipynb)).

**Price forecast** (`src/price_model.py`): linear regression on the residual load (ENTSO-E load forecast minus the weather-based wind and solar forecast), yesterday's prices, weekend and hour of day, refitted every day on all past data.

## Repository

| Path                   | Content                                                                                 |
| ---------------------- | --------------------------------------------------------------------------------------- |
| `notebooks/01` to `06` | exploration, battery model, naive forecasts, linear model, gradient boosting comparison, weather-based wind and solar forecast |
| `src/`                 | data download, battery model, forecasts, live pipeline                                  |
| `live/`                | live bids, ledger and charts, updated daily by GitHub Actions                           |

## Data

Day-ahead prices: [Energy-Charts](https://energy-charts.info) (Fraunhofer ISE), CC BY 4.0. Load forecasts, wind and solar forecasts and actual generation: [ENTSO-E Transparency Platform](https://transparency.entsoe.eu). Weather forecasts: [Open-Meteo](https://open-meteo.com), CC BY 4.0, from the ECMWF IFS model.

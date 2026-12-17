# Battery Trading in the German Day-Ahead Market

**How much can a battery earn trading in the German day-ahead market, and how much of that depends on forecasting?**

This project models a 1 MW / 2 MWh battery trading in the German day-ahead auction, compares forecasting strategies in a walk-forward backtest, and **forward-tests the best one live**: every morning, bids are generated and committed before the auction closes, then settled at the actual clearing prices.

## Live paper trading

<!-- LIVE START -->

**Live paper trading starts with the first settled day.** Bids for the next delivery day are already on record in `live/bids/`.

<!-- LIVE END -->

## How the day-ahead market works

Every day around 12:00, a single auction sets the electricity price for each 15-minute period of the following day. Power plants offer roughly at their marginal cost, sorted from cheap to expensive (the **merit order**), and the most expensive plant still needed sets the price for everyone. Wind and solar have almost no marginal cost, so what matters for the price is the **residual load**: demand minus wind and solar, the part conventional plants must cover. Low residual load (sunny, windy, weekends) means cheap or even negative prices; high residual load (calm winter evenings) means expensive gas plants set the price.

A battery earns from the **spread**: it charges when power is cheap and discharges when it is expensive. But it has to submit its bids **before** the auction clears, so it trades on a forecast.

## Backtest results

Walk-forward backtest, March to November 2026, same battery for all strategies. **Capture rate** = profit as a share of what perfect foresight would have earned.

| Forecast                                      | Capture rate |
| --------------------------------------------- | ------------ |
| Perfect foresight (upper bound)               | 100%         |
| **Linear model on residual load** (used live) | **89%**      |
| Naive: same as yesterday                      | 80%          |
| Naive: same as last week                      | 81%          |

![Forecast vs actual](figures/04_forecast_week.png)

**Model choice.** A gradient boosting model had a lower forecast error but traded worse on the test period (July to November): prices rose steadily into the autumn, and tree-based models cannot extrapolate beyond the price levels they were trained on. A few mistimed peak days cost more than its small accuracy gains elsewhere. The simpler linear model went live, following a decision rule set before the comparison ([notebook 05](notebooks/05_gradient_boosting.ipynb)).

## How it works

```
ENTSO-E forecasts (load, wind, solar) ─┐
                                       ├─► price forecast ─► battery optimisation ─► bids before 12:00
Energy-Charts prices (history) ────────┘    (linear model,     (MILP, 15-min periods)        │
                                             refitted daily)                                  ▼
                                                                         settlement at actual prices ─► P&L
```

**Battery model** (`src/battery.py`): 1 MW / 2 MWh, 88% round-trip efficiency, usable range 5 to 95%, degradation cost 20 €/MWh discharged, exchange fee 0.10 €/MWh traded, no simultaneous charging and discharging, and an end-of-day state-of-charge target of 50%. Formulated as a mixed-integer linear program and solved per day.

**Price forecast** (`src/price_model.py`): linear regression on the residual load forecast, yesterday's prices, weekend and hour of day, refitted every day on all past data.

## Repository

| Path                   | Content                                                                                 |
| ---------------------- | --------------------------------------------------------------------------------------- |
| `notebooks/01` to `05` | exploration, battery model, naive forecasts, linear model, gradient boosting comparison |
| `src/`                 | data download, battery model, forecasts, live pipeline                                  |
| `live/`                | live bids, ledger and charts, updated daily by GitHub Actions                           |

## Data

Day-ahead prices: [Energy-Charts](https://energy-charts.info) (Fraunhofer ISE), CC BY 4.0. Load, wind and solar forecasts: [ENTSO-E Transparency Platform](https://transparency.entsoe.eu).

# GRIDMIND — first prototype

The intelligence layer for an electricity network, at prototype scale:
**predict → optimize → simulate → measure**, on a 4-bus digital twin.

## What it does

| Step | Module | What happens |
|---|---|---|
| 1. Data | `gridmind/data.py` | Hourly year of demand (city + industry), solar and wind capacity factors, weather and price. Ships a seeded synthetic Iberia-shaped year; `load_opsd()` reads real Open Power System Data (ENTSO-E) for any country. |
| 2. Forecast | `gridmind/forecast.py` | Day-ahead gradient-boosted models for demand, solar and wind using weather *forecasts* (with realistic error), calendar and ≥24 h lags. Scored against seasonal-naive persistence. Train Jan–Sep, test Oct–Dec. |
| 3. Digital twin | `gridmind/grid.py` | PyPSA linear optimal power flow: 4 buses, 4 lines with thermal limits and KVL, wind/solar/CCGT/OCGT, load shedding priced at VOLL (3,000 €/MWh). |
| 4. Optimize | `gridmind/grid.py`, `simulate.py` | 200 MW / 800 MWh battery (sited by a study across all buses) + 15 % shiftable industrial load. Each day: **plan on forecasts**, then **operate on actuals** with the planned schedules fixed and gas re-dispatched. |
| 5. Measure | `run.py` | Baseline (no battery, no flex, perfect real-time gas dispatch) vs GRIDMIND vs a perfect-foresight upper bound. Cost, CO₂, curtailment, congestion, unserved energy. |

## Run

```bash
pip install -r requirements.txt
python run.py                                         # synthetic year
python run.py --opsd time_series_60min_singleindex.csv ES 2019   # real data, Spain 2019
```
Outputs land in `results/` (synthetic) or `results_<COUNTRY>_<YEAR>/` (real) (`summary.json`, `daily_results.csv`, `forecast_scores.csv`, `battery_siting.csv`). Runtime ≈ 10 min on a laptop.

Real data: download `time_series_60min_singleindex.csv` from
https://data.open-power-system-data.org/time_series/ (covers 2015–2020).

## Honest limits

- Real-data run (Spain 2019) uses measured load, wind and solar but no weather inputs yet, on a modeled 4-bus grid scaled to ~1 GW.
- Linear DC power flow, no unit commitment, ramping, reserves or losses beyond the battery.
- Battery and flex schedules are fixed in operation (no intraday re-optimization), so forecast errors flow through as real costs.
- Advisory only: nothing here should control real infrastructure.

## Next steps

1. Real ENTSO-E/OPSD data for Spain and Portugal, real weather (ERA5/Open-Meteo).
2. Rolling intraday re-optimization and probabilistic forecasts.
3. Reserve and ramping constraints; unit commitment for gas.
4. Larger network (PyPSA-Eur) and a validation partner.

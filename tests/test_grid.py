"""Checks on the grid model, on two days of the built-in synthetic year. No download needed."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
from gridmind import grid, simulate
from gridmind.data import synthetic_iberia


@pytest.fixture(scope="module")
def year():
    return synthetic_iberia()


@pytest.fixture(scope="module")
def two_days(year):
    return year.loc["2025-10-06":"2025-10-07"]


def test_synthetic_year_is_repeatable_and_physical(year):
    assert year.equals(synthetic_iberia())
    assert year[["wind_cf", "solar_cf"]].min().min() >= 0
    assert year[["wind_cf", "solar_cf"]].max().max() <= 1


def test_generation_meets_demand_every_hour(two_days):
    network = grid.solve(grid.build(two_days))
    demand = (two_days["demand_city"] + two_days["demand_industry"]).values
    assert network.generators_t.p.sum(axis=1).values == pytest.approx(demand, rel=1e-4)
    assert grid.metrics(network, two_days)["shed_mwh"] == pytest.approx(0, abs=1e-3)


def test_battery_never_makes_perfect_foresight_worse(two_days):
    without = grid.solve(grid.build(two_days))
    with_battery = grid.solve(grid.build(two_days, battery_bus="SOUTH"))
    assert with_battery.objective <= without.objective + 1e-3


def test_intraday_forecast_uses_only_past_hours(two_days):
    actual = two_days.iloc[:24]
    day_ahead = actual * 0.9
    changed = actual.copy()
    changed.iloc[6:] = 0.5
    updated = simulate.intraday_forecast(day_ahead, actual, 6)
    assert updated.equals(simulate.intraday_forecast(day_ahead, changed, 6))

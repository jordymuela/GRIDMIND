"""Rolling day-ahead simulation: plan on forecasts, operate on actuals.

For each day:
  1. PLAN  - solve the OPF on *forecast* demand and renewables with the battery
             and flexible industrial demand available.
  2. OPERATE - fix the planned battery/flex schedules, then re-dispatch the
             conventional fleet on *actual* conditions (real-time balancing).
Baseline: no battery, no flexibility, dispatched on actuals (a generous
baseline: perfect real-time dispatch of the existing fleet).
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from . import grid


def _schedule(plan: grid.pypsa.Network) -> pd.DataFrame:
    """Planned storage dispatch (+ = discharge into the grid), one column per unit."""
    return plan.storage_units_t.p.copy()


def _operate(actual: pd.DataFrame, plan,
             battery_bus: str | None = None, flex_share: float = 0.0) -> dict:
    n = grid.build(actual)
    if plan is not None:
        su = plan if isinstance(plan, pd.DataFrame) else _schedule(plan)
        buses = {"battery": battery_bus, "flex_industry": "INDUSTRY"}
        for name in su:
            n.add("Load", f"fixed_{name}", bus=buses[name], p_set=(-su[name]).values)
    grid.solve(n)
    m = grid.metrics(n, actual)
    m["override"] = 0
    if plan is not None and m["shed_mwh"] > 1e-3:
        # Safety layer: the planned schedule would leave demand unserved, so the operator
        # overrides it and re-dispatches battery and flexible load on what is happening now.
        n = grid.solve(grid.build(actual, battery_bus=battery_bus, flex_share=flex_share))
        m = grid.metrics(n, actual)
        m["override"] = 1
        plan = n
    if plan is not None:
        su = plan if isinstance(plan, pd.DataFrame) else _schedule(plan)
        m["battery_throughput_mwh"] = su.clip(lower=0).sum().get("battery", 0.0)
        m["flex_shifted_mwh"] = su.clip(lower=0).sum().get("flex_industry", 0.0)
    return m


FC_COLS = ["demand_city", "demand_industry", "solar_cf", "wind_cf"]


def intraday_forecast(day_ahead: pd.DataFrame, actual: pd.DataFrame, k: int, tau_h: float = 6.0) -> pd.DataFrame:
    """Update the day-ahead forecast at hour k using only what is known then.

    The forecast error observed in hour k-1 is carried forward and fades with lead
    time (e-folding tau_h hours), the standard bias-correction used in intraday markets.
    """
    err = actual[FC_COLS].iloc[k - 1] - day_ahead[FC_COLS].iloc[k - 1]
    lead = np.arange(len(day_ahead) - k) + 1
    out = day_ahead.iloc[k:].copy()
    out[FC_COLS] = day_ahead[FC_COLS].iloc[k:].values + np.outer(np.exp(-lead / tau_h), err.values)
    out[["solar_cf", "wind_cf"]] = out[["solar_cf", "wind_cf"]].clip(0, 1)
    return out


def plan_intraday(actual: pd.DataFrame, day_ahead: pd.DataFrame, battery_bus: str,
                  flex_share: float, every_h: int = 6) -> pd.DataFrame:
    """Re-plan storage every `every_h` hours on updated forecasts; return the executed schedule."""
    plan = grid.solve(grid.build(day_ahead, battery_bus=battery_bus, flex_share=flex_share))
    sched = _schedule(plan)
    soc = plan.storage_units_t.state_of_charge
    target = soc.iloc[-1]  # end the day where the day-ahead plan ends (daily cycle)
    for k in range(every_h, len(actual), every_h):
        info = intraday_forecast(day_ahead, actual, k)
        n = grid.build(info, battery_bus=battery_bus, flex_share=flex_share)
        for u in n.storage_units.index:
            n.storage_units.loc[u, "cyclic_state_of_charge"] = False
            n.storage_units.loc[u, "state_of_charge_initial"] = soc[u].iloc[k - 1]
            setpoint = pd.Series(np.nan, index=n.snapshots)
            setpoint.iloc[-1] = target[u]
            n.storage_units_t.state_of_charge_set[u] = setpoint
        n = grid.solve(n)
        sched.iloc[k:] = n.storage_units_t.p[sched.columns].values
        soc.iloc[k:] = n.storage_units_t.state_of_charge[soc.columns].values
    return sched


def run(actuals: pd.DataFrame, forecasts: pd.DataFrame, battery_bus: str = "SOUTH",
        flex_share: float = 0.15, perfect_foresight: bool = False,
        replan_every_h: int | None = None) -> dict[str, pd.DataFrame]:
    days = sorted(set(forecasts.index.normalize()))
    rows = {"baseline": [], "gridmind": []}
    for d in days:
        win = slice(d, d + pd.Timedelta(hours=23))
        act = actuals.loc[win]
        if len(act) < 24:
            continue
        rows["baseline"].append({"day": d, **_operate(act, None)})
        info = act.copy() if perfect_foresight else act.assign(**forecasts.loc[win])
        if replan_every_h and not perfect_foresight:
            plan = plan_intraday(act, info, battery_bus, flex_share, replan_every_h)
        else:
            plan = grid.solve(grid.build(info, battery_bus=battery_bus, flex_share=flex_share))
        rows["gridmind"].append({"day": d, **_operate(act, plan, battery_bus, flex_share)})
    return {k: pd.DataFrame(v).set_index("day") for k, v in rows.items()}

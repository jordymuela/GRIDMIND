r"""Digital twin of a small 4-bus transmission network, built with PyPSA.

        NORTH (wind 700 MW)
            |  350 MW
  SOUTH ----+---- CITY (gas CCGT 650 MW, OCGT 500 MW, 62% of load)
 (solar     \  400 MW      |
  900 MW)    \             | 300 MW
              \--250 MW-- INDUSTRY (38% of load, part of it flexible)

Linear optimal power flow (KVL via line reactances) with HiGHS.
Unserved energy is priced at VOLL so the optimizer can only drop load as a
last resort; any shedding counts as a reliability violation.
"""
from __future__ import annotations
import logging
import pandas as pd
import pypsa
pypsa.options.api.legacy_string_dtype = True

logging.getLogger("pypsa").setLevel(logging.ERROR)
logging.getLogger("linopy").setLevel(logging.ERROR)

VOLL = 3000.0  # EUR/MWh
GEN = {  # name: bus, p_nom MW, marginal cost EUR/MWh, tCO2/MWh
    "wind": ("NORTH", 700, 0.0, 0.0),
    "solar": ("SOUTH", 900, 0.0, 0.0),
    "ccgt": ("CITY", 650, 75.0, 0.37),
    "ocgt": ("CITY", 500, 130.0, 0.55),
}
SYSTEM_PEAK: float | None = None  # set once from the full dataset so every daily window sees the same grid
LINES = [("NORTH", "CITY", 350), ("SOUTH", "CITY", 400),
         ("SOUTH", "INDUSTRY", 250), ("CITY", "INDUSTRY", 300)]


def build(ts: pd.DataFrame, battery_bus: str | None = None, battery_mw: float = 200,
          battery_h: float = 4, flex_share: float = 0.0) -> pypsa.Network:
    n = pypsa.Network()
    n.set_snapshots(ts.index.tz_localize(None) if ts.index.tz is not None else ts.index)
    for b in ("NORTH", "SOUTH", "CITY", "INDUSTRY"):
        n.add("Bus", b, v_nom=220)
    # Lines were sized for a ~1.2 GW peak; scale them up if the data's peak is higher
    peak = SYSTEM_PEAK or (ts["demand_city"] + ts["demand_industry"]).max()
    line_scale = max(1.0, peak / 1180)
    for a, b, cap in LINES:
        n.add("Line", f"{a}-{b}", bus0=a, bus1=b, s_nom=cap * line_scale, x=10.0, r=0.5)
    # Firm capacity must cover peak demand with a 5% margin (adequacy, as a real system plans it)
    for g, (bus, p, mc, co2) in GEN.items():
        if g == "ocgt":
            p = max(p, 1.05 * peak - GEN["ccgt"][1])
        n.add("Generator", g, bus=bus, p_nom=p, marginal_cost=mc)
    n.generators_t.p_max_pu["wind"] = ts["wind_cf"].values
    n.generators_t.p_max_pu["solar"] = ts["solar_cf"].values
    n.add("Load", "city", bus="CITY", p_set=ts["demand_city"].values)
    n.add("Load", "industry", bus="INDUSTRY", p_set=ts["demand_industry"].values)
    for b in ("CITY", "INDUSTRY"):
        n.add("Generator", f"shed_{b}", bus=b, p_nom=2000, marginal_cost=VOLL)
    if battery_bus:
        n.add("StorageUnit", "battery", bus=battery_bus, p_nom=battery_mw, max_hours=battery_h,
              efficiency_store=0.95, efficiency_dispatch=0.95, cyclic_state_of_charge=True,
              marginal_cost=2.0)  # small wear cost discourages useless cycling
    if flex_share > 0:
        # Load shifting within the window: lossless, energy-neutral "virtual storage".
        p = flex_share * ts["demand_industry"].max()
        n.add("StorageUnit", "flex_industry", bus="INDUSTRY", p_nom=p, max_hours=4,
              cyclic_state_of_charge=True, marginal_cost=4.0)  # cost of rescheduling processes
    return n


def solve(n: pypsa.Network) -> pypsa.Network:
    status, cond = n.optimize(solver_name="highs", solver_options={"output_flag": False})
    if status != "ok":
        raise RuntimeError(f"OPF failed: {status} {cond}")
    return n


def metrics(n: pypsa.Network, ts: pd.DataFrame, fixed_injection: pd.Series | None = None) -> dict:
    p = n.generators_t.p
    avail = ts[["wind_cf", "solar_cf"]].mul([GEN["wind"][1], GEN["solar"][1]])
    curtail = (avail["wind_cf"] - p["wind"]).clip(lower=0).sum() + (avail["solar_cf"] - p["solar"]).clip(lower=0).sum()
    shed = p[[c for c in p if c.startswith("shed")]].sum().sum()
    fuel = sum(p[g].sum() * GEN[g][2] for g in ("ccgt", "ocgt"))
    co2 = sum(p[g].sum() * GEN[g][3] for g in ("ccgt", "ocgt"))
    loading = n.lines_t.p0.abs() / n.lines.s_nom
    demand = ts["demand_city"].sum() + ts["demand_industry"].sum()
    return dict(cost_eur=fuel + shed * 3000.0, fuel_eur=fuel, co2_t=co2, curtailed_mwh=curtail,
                shed_mwh=shed, renewable_mwh=p["wind"].sum() + p["solar"].sum(),
                demand_mwh=demand, congested_line_hours=int((loading > 0.99).sum().sum()))

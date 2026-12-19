"""GRIDMIND prototype end-to-end run.

  python run.py                      # synthetic Iberia-shaped year
  python run.py --opsd data.csv ES   # real Open Power System Data for a country
"""
from __future__ import annotations
import json, sys, time, warnings
from pathlib import Path
import pandas as pd

warnings.filterwarnings("ignore")
from gridmind.data import synthetic_iberia, load_opsd
from gridmind.forecast import fit_predict
from gridmind import grid, simulate



def main():
    OUT = None
    if "--opsd" in sys.argv:
        i = sys.argv.index("--opsd")
        year = int(sys.argv[i + 3]) if len(sys.argv) > i + 3 and sys.argv[i + 3].isdigit() else None
        wx = sys.argv[sys.argv.index("--weather") + 1] if "--weather" in sys.argv else None
        data = load_opsd(sys.argv[i + 1], sys.argv[i + 2], year, wx)
        year = year or data.index[-1].year
        source = f"Open Power System Data (ENTSO-E) {sys.argv[i + 2]} {year}, scaled to a ~1 GW system"
        out_name = f"results_{sys.argv[i + 2]}_{year}" + ("_weather" if wx else "")
        if wx:
            source += " + ERA5 weather (Open-Meteo) with simulated day-ahead forecast error"
    else:
        data, source, year = synthetic_iberia(), "synthetic Iberia-shaped year (seeded)", 2025
        out_name = "results"
    OUT = Path(__file__).parent / out_name
    OUT.mkdir(exist_ok=True)
    grid.SYSTEM_PEAK = float((data["demand_city"] + data["demand_industry"]).max())
    split = f"{year}-10-01"
    t0 = time.time()

    print("1/4 forecasting ...")
    fc, scores = fit_predict(data, split)
    if "tso_load_fc" in data:
        tot = data[["demand_city", "demand_industry"]].sum(axis=1).loc[split:]
        ours = fc[["demand_city", "demand_industry"]].sum(axis=1)
        tso = data["tso_load_fc"].loc[split:]
        scores = pd.concat([scores, pd.DataFrame([dict(
            target="total_demand", mae=(ours - tot).abs().mean(),
            nmae_pct=100 * (ours - tot.loc[ours.index]).abs().mean() / tot.mean(),
            naive_nmae_pct=float("nan"),
            skill_pct=float("nan"), tso_nmae_pct=100 * (tso - tot).abs().mean() / tot.mean())])])
    scores.to_csv(OUT / "forecast_scores.csv", index=False)

    print("2/4 battery siting study (perfect foresight, test period) ...")
    test = data.loc[split:]
    base_pf = grid.metrics(grid.solve(grid.build(test)), test)
    siting = []
    for bus in ("NORTH", "SOUTH", "CITY", "INDUSTRY"):
        m = grid.metrics(grid.solve(grid.build(test, battery_bus=bus)), test)
        siting.append(dict(bus=bus, saving_eur=base_pf["cost_eur"] - m["cost_eur"],
                           co2_avoided_t=base_pf["co2_t"] - m["co2_t"],
                           curtailment_avoided_mwh=base_pf["curtailed_mwh"] - m["curtailed_mwh"]))
    siting = pd.DataFrame(siting).sort_values("saving_eur", ascending=False)
    siting.to_csv(OUT / "battery_siting.csv", index=False)
    best_bus = siting.iloc[0]["bus"]

    print(f"3/4 rolling day-ahead simulation, battery at {best_bus} ...")
    res = simulate.run(data, fc.loc[split:], battery_bus=best_bus, flex_share=0.15)
    print("4/4 perfect-foresight upper bound ...")
    ub = simulate.run(data, fc.loc[split:], battery_bus=best_bus, flex_share=0.15, perfect_foresight=True)

    daily = res["baseline"].add_prefix("base_").join(res["gridmind"].add_prefix("gm_")).join(
        ub["gridmind"].add_prefix("pf_"))
    daily.to_csv(OUT / "daily_results.csv")
    b, g, p = (x.sum() for x in (res["baseline"], res["gridmind"], ub["gridmind"]))

    def pct(a, z):
        return round(100 * (a - z) / a, 1) if a else 0.0
    summary = dict(
        source=source, test_period=f"{daily.index[0].date()} to {daily.index[-1].date()}",
        days=len(daily), runtime_s=round(time.time() - t0),
        forecast=scores.round(2).to_dict("records"), siting=siting.round(0).to_dict("records"),
        battery=dict(bus=best_bus, mw=200, mwh=800), flex_share_industry=0.15,
        baseline={k: round(float(v), 1) for k, v in b.items()},
        gridmind={k: round(float(v), 1) for k, v in g.items()},
        perfect_foresight={k: round(float(v), 1) for k, v in p.items()},
        improvement=dict(
            cost_pct=pct(b.cost_eur, g.cost_eur), cost_eur=round(b.cost_eur - g.cost_eur),
            co2_pct=pct(b.co2_t, g.co2_t), co2_t=round(b.co2_t - g.co2_t),
            curtailment_pct=pct(b.curtailed_mwh, g.curtailed_mwh),
            congestion_pct=pct(b.congested_line_hours, g.congested_line_hours),
            renewable_share_base=round(100 * b.renewable_mwh / b.demand_mwh, 1),
            renewable_share_gm=round(100 * g.renewable_mwh / g.demand_mwh, 1),
            override_days=int(g.get("override", 0)),
            shed_base_mwh=round(b.shed_mwh, 1), shed_gm_mwh=round(g.shed_mwh, 1),
            capture_of_perfect_pct=round(100 * (b.cost_eur - g.cost_eur) / (b.cost_eur - p.cost_eur), 1),
        ),
    )
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary["improvement"], indent=2))


if __name__ == "__main__":
    main()

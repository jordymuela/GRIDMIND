"""Add an intraday re-planning scenario to an existing real-data run.

  python run_intraday.py --opsd ts60.csv ES 2019 --weather data/weather_ES_2019.csv [--every 6]

Reads results_<C>_<Y>_weather/ (baseline, day-ahead GRIDMIND, perfect foresight),
runs GRIDMIND with re-planning every N hours, and writes intraday_* files beside them.
"""
from __future__ import annotations
import json, sys, warnings
from pathlib import Path
import pandas as pd

warnings.filterwarnings("ignore")
from gridmind.data import load_opsd
from gridmind.forecast import fit_predict
from gridmind import grid, simulate

i = sys.argv.index("--opsd")
csv, country, year = sys.argv[i + 1], sys.argv[i + 2], int(sys.argv[i + 3])
wx = sys.argv[sys.argv.index("--weather") + 1] if "--weather" in sys.argv else None
every = int(sys.argv[sys.argv.index("--every") + 1]) if "--every" in sys.argv else 6
OUT = Path(__file__).parent / (f"results_{country}_{year}" + ("_weather" if wx else ""))

data = load_opsd(csv, country, year, wx)
grid.SYSTEM_PEAK = float((data["demand_city"] + data["demand_industry"]).max())
split = f"{year}-10-01"
summary = json.loads((OUT / "summary.json").read_text())
bus = summary["battery"]["bus"]
fc, _ = fit_predict(data, split)
res = simulate.run(data, fc.loc[split:], battery_bus=bus, flex_share=0.15, replan_every_h=every)
res["gridmind"].add_prefix("id_").to_csv(OUT / "intraday_daily.csv")
g = res["gridmind"].sum()
b, da, p = summary["baseline"], summary["gridmind"], summary["perfect_foresight"]
summary["gridmind_intraday"] = {k: round(float(v), 1) for k, v in g.items()}
summary["intraday"] = dict(
    every_h=every,
    cost_pct=round(100 * (b["cost_eur"] - g.cost_eur) / b["cost_eur"], 2),
    cost_eur=round(b["cost_eur"] - g.cost_eur),
    capture_of_perfect_pct=round(100 * (b["cost_eur"] - g.cost_eur) / (b["cost_eur"] - p["cost_eur"]), 1),
    capture_day_ahead_pct=round(100 * (b["cost_eur"] - da["cost_eur"]) / (b["cost_eur"] - p["cost_eur"]), 1),
    shed_mwh=round(float(g.shed_mwh), 1), override_days=int(g.override),
)
(OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
print(json.dumps(summary["intraday"], indent=2))

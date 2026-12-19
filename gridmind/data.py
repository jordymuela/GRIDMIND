"""Data layer.

Two sources share one schema (hourly, UTC index):
  demand_city, demand_industry   [MW]
  solar_cf, wind_cf              [0-1 capacity factor]
  temp_c, wind_ms, ghi           [weather drivers]
  price                          [EUR/MWh, wholesale reference]

- `synthetic_iberia()` builds a physically grounded year shaped like the
  Iberian system (solar geometry, Weibull wind with weather regimes,
  temperature-driven demand, weekday/holiday patterns). Deterministic seed.
- `load_opsd()` reads the Open Power System Data 60-min package for a
  country (e.g. "ES", "PT", "DE") when that CSV is available locally.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

LAT = 39.5  # central Iberia


def _solar_cf(idx: pd.DatetimeIndex, cloud: np.ndarray) -> np.ndarray:
    doy = idx.dayofyear.values
    hour = idx.hour.values + 0.5
    decl = np.radians(23.44) * np.sin(2 * np.pi * (284 + doy) / 365)
    lat = np.radians(LAT)
    ha = np.radians(15 * (hour - 12.5))  # solar noon ~12:30 UTC in Iberia
    cos_z = np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.cos(ha)
    clear = np.clip(cos_z, 0, None) ** 1.15
    return np.clip(clear * (1 - 0.75 * cloud) * 0.92, 0, 1)


def synthetic_iberia(year: int = 2025, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range(f"{year}-01-01", f"{year}-12-31 23:00", freq="h")  # naive UTC
    n = len(idx)
    doy = idx.dayofyear.values
    hour = idx.hour.values

    # Weather regimes: AR(1) processes at daily scale, interpolated hourly
    days = n // 24 + 2
    def ar1(phi, sigma):
        x = np.zeros(days)
        for i in range(1, days):
            x[i] = phi * x[i - 1] + rng.normal(0, sigma)
        return np.repeat(x, 24)[:n]

    cloud_reg = ar1(0.7, 0.35)
    cloud = np.clip(0.25 + 0.2 * np.cos(2 * np.pi * (doy - 15) / 365) + 0.25 * cloud_reg
                    + rng.normal(0, 0.05, n), 0, 1)
    temp = (15.5 - 8.5 * np.cos(2 * np.pi * (doy - 20) / 365)
            + 5.5 * np.sin(2 * np.pi * (hour - 9) / 24) + 2.5 * ar1(0.8, 0.6)
            + rng.normal(0, 0.6, n))
    wind_reg = ar1(0.75, 0.45)
    wind_ms = np.clip(8.4 + 1.4 * np.cos(2 * np.pi * (doy - 30) / 365) + 3.4 * wind_reg
                      + 0.6 * np.sin(2 * np.pi * (hour - 15) / 24) + rng.normal(0, 0.8, n), 0, 30)

    solar_cf = _solar_cf(idx, cloud)
    ghi = solar_cf * 1000
    # Power curve: cut-in 3, rated 12.5, cut-out 25 m/s
    wind_cf = np.where(wind_ms < 3, 0, np.where(wind_ms < 12.5, ((wind_ms - 3) / 9.5) ** 3, 1))
    wind_cf = np.where(wind_ms > 25, 0, wind_cf) * 0.95

    # Demand: daily shape + weekday + heating/cooling degree effects
    dow = idx.dayofweek.values
    daily = (0.82 + 0.10 * np.exp(-((hour - 9.5) / 2.5) ** 2)
             + 0.16 * np.exp(-((hour - 19.5) / 2.8) ** 2) - 0.12 * np.exp(-((hour - 3.5) / 3) ** 2))
    weekday = np.where(dow >= 5, 0.88, 1.0)
    hdd = np.clip(16 - temp, 0, None)
    cdd = np.clip(temp - 22, 0, None)
    city = 620 * daily * weekday * (1 + 0.014 * hdd + 0.022 * cdd) + rng.normal(0, 8, n)
    shift = ((hour >= 6) & (hour < 22)).astype(float)
    industry = 380 * (0.78 + 0.22 * shift) * np.where(dow >= 5, 0.72, 1.0) + rng.normal(0, 6, n)

    # Reference wholesale price: merit order on residual load + gas noise
    residual = city + industry - 900 * solar_cf - 700 * wind_cf
    price = np.clip(35 + 0.085 * residual + 8 * ar1(0.9, 0.4) + rng.normal(0, 4, n), -5, 300)

    return pd.DataFrame(dict(demand_city=city, demand_industry=industry, solar_cf=solar_cf,
                             wind_cf=wind_cf, temp_c=temp, wind_ms=wind_ms, ghi=ghi,
                             price=price), index=idx)


def load_opsd(csv_path: str, country: str = "ES", year: int | None = None,
              weather_csv: str | None = None) -> pd.DataFrame:
    """Map OPSD time_series_60min_singleindex.csv into the GRIDMIND schema.

    Real load is split 62/38 between city and industry buses; capacity factors
    are actual generation divided by the year's max (a proxy for installed capacity).
    Weather columns come from the OPSD weather package if merged, else NaN.
    """
    df = pd.read_csv(csv_path, index_col="utc_timestamp", parse_dates=True, low_memory=False)
    df.index = pd.to_datetime(df.index, utc=True).tz_localize(None)
    if year:
        df = df.loc[str(year)]
    c = country
    load = df[f"{c}_load_actual_entsoe_transparency"].interpolate(limit=3)
    solar = df[f"{c}_solar_generation_actual"].interpolate(limit=3)
    wind = df[f"{c}_wind_onshore_generation_actual"].interpolate(limit=3)
    scale = 1000 / load.mean()  # rescale the country to a ~1 GW test system
    out = pd.DataFrame(dict(
        demand_city=0.62 * load * scale, demand_industry=0.38 * load * scale,
        solar_cf=solar / solar.max(), wind_cf=wind / wind.max(),
    ))
    tso = df.get(f"{c}_load_forecast_entsoe_transparency")
    if tso is not None:
        out["tso_load_fc"] = tso * scale  # the grid operator's own day-ahead forecast
    price_col = next((k for k in df.columns if k.startswith(f"{c}_price_day_ahead")), None)
    out["price"] = df[price_col] if price_col else np.nan
    if weather_csv:  # observed hourly weather (e.g. Open-Meteo ERA5 archive), averaged over sites
        wx = pd.read_csv(weather_csv, index_col=0, parse_dates=True)
        out = out.join(wx[["temp_c", "wind_ms", "ghi"]], how="left")
    else:
        for k in ("temp_c", "wind_ms", "ghi"):
            out[k] = np.nan
    return out.dropna(subset=["demand_city", "solar_cf", "wind_cf"])

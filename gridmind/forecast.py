"""Day-ahead forecasting of demand and renewable output.

Forecasts for day D are made with information available on D-1: weather
*forecasts* for D (true weather plus NWP-like error growing with lead time),
calendar features, and load/generation lags of at least 24 h.
Model: gradient-boosted trees. Benchmark: seasonal-naive persistence.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from .data import _solar_cf

# Spanish national holidays (fixed dates); Easter-based ones are left out
HOLIDAYS = ["01-01", "01-06", "05-01", "08-15", "10-12", "11-01", "12-06", "12-08", "12-25"]
TARGETS = ["demand_city", "demand_industry", "solar_cf", "wind_cf"]


def weather_forecast(df: pd.DataFrame, seed: int = 11) -> pd.DataFrame:
    """Simulate a day-ahead numerical weather prediction from observed weather."""
    rng = np.random.default_rng(seed)
    n = len(df)
    def err(sigma, phi=0.9):
        e = np.zeros(n)
        for i in range(1, n):
            e[i] = phi * e[i - 1] + rng.normal(0, sigma * np.sqrt(1 - phi**2))
        return e
    return pd.DataFrame(dict(
        temp_fc=df.temp_c + err(1.3),
        wind_fc=np.clip(df.wind_ms + err(1.4), 0, None),
        ghi_fc=np.clip(df.ghi * (1 + err(0.18)), 0, None),
    ), index=df.index)


def features(df: pd.DataFrame, wx: pd.DataFrame, target: str) -> pd.DataFrame:
    X = wx.copy()
    local = df.index.tz_localize("UTC").tz_convert("Europe/Madrid")  # people live on local time (DST)
    X["hour"] = local.hour
    X["dow"] = local.dayofweek
    X["holiday"] = pd.Index(local.strftime("%m-%d")).isin(HOLIDAYS).astype(int)
    X["season"] = np.cos(2 * np.pi * (df.index.dayofyear - 172) / 365)
    X["clear_sky"] = _solar_cf(df.index, np.zeros(len(df)))
    X = X.dropna(axis=1, how="all")  # e.g. real data without weather columns
    X["lag24"] = df[target].shift(24)
    X["lag168"] = df[target].shift(168)
    X["lag24_mean"] = df[target].shift(24).rolling(24).mean()
    return X


def naive(df: pd.DataFrame, target: str) -> pd.Series:
    lag = 168 if target.startswith("demand") else 24
    return df[target].shift(lag)


def fit_predict(df: pd.DataFrame, split: str):
    """Train on data before `split`, forecast everything after. Returns forecasts and scores."""
    wx = weather_forecast(df)
    fc, scores = pd.DataFrame(index=df.index), []
    for t in TARGETS:
        X = features(df, wx, t)
        y = df[t]
        train = (df.index < split) & X.notna().all(axis=1)
        test = df.index >= split
        m = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, random_state=0)
        m.fit(X[train], y[train])
        pred = pd.Series(m.predict(X[test]), index=df.index[test])
        if t.endswith("_cf"):
            pred = pred.clip(0, 1)
        fc[t] = pred
        base = naive(df, t)[test]
        mae, mae_b = (pred - y[test]).abs().mean(), (base - y[test]).abs().mean()
        scale = y[test].mean()
        scores.append(dict(target=t, mae=mae, nmae_pct=100 * mae / scale,
                           naive_nmae_pct=100 * mae_b / scale,
                           skill_pct=100 * (1 - mae / mae_b)))
    return fc.dropna(), pd.DataFrame(scores)

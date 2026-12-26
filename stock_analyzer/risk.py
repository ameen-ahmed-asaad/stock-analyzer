"""Position sizing and long/short transforms applied on top of any strategy signal.
All transforms are causal: they only use data up to and including each bar."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import periods_per_year
from .strategies import Strategy


def vol_target(df: pd.DataFrame, position: pd.Series, target: float = 0.20, lookback: int = 20,
               max_size: float = 1.0) -> pd.Series:
    """Scale exposure so the asset's recent volatility maps to `target` annual volatility.
    Calm market -> bigger position (capped at max_size, no leverage by default); wild market -> smaller."""
    ppy = periods_per_year(df)
    vol = df["Close"].pct_change().rolling(lookback, min_periods=lookback).std() * np.sqrt(ppy)
    scale = (target / vol).clip(upper=max_size).fillna(0.0)
    # trade size in steps of 10% so tiny daily changes don't generate fees every day
    scale = (scale * 10).round() / 10
    return (position * scale).clip(-max_size, max_size)


def long_short(position: pd.Series) -> pd.Series:
    """Trend signals: 1 -> long, 0 -> short."""
    return position * 2 - 1


def wrap(strategy: Strategy, sizing: str = "full", short: bool = False, target_vol: float = 0.20) -> Strategy:
    """Return a new Strategy with the same parameter grid and the transforms applied."""
    if sizing == "full" and not short:
        return strategy
    allow_short = short and strategy.kind == "trend"

    def fn(df, **params):
        full = {**strategy.defaults, **params}
        pos = strategy.fn(df, **full)
        if allow_short:
            # don't go short while indicators are still warming up (they read as "no signal" = 0)
            lookbacks = [v for v in full.values() if isinstance(v, (int, float)) and v >= 5]
            warm = int(max(lookbacks + [26])) + 30
            pos = long_short(pos)
            pos.iloc[:warm] = pos.iloc[:warm].clip(lower=0)
        if sizing == "vol":
            pos = vol_target(df, pos, target_vol)
        return pos

    return Strategy(fn, dict(strategy.defaults), dict(strategy.grid), strategy.kind)

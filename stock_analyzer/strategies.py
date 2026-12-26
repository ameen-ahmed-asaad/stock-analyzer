"""Parameterised trading strategies.

Each strategy is fn(df, **params) -> position Series (1 = long, 0 = flat), using only
information available at each bar's close. The backtester holds that position during
the NEXT bar, so there is no look-ahead.

STRATEGIES maps a display name to a Strategy(fn, defaults, grid) used by the optimizer.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from .indicators import adx, atr, bollinger, donchian, ema, keltner, macd, rsi, sma, stochastic


def hold_state(entry: pd.Series, exit_: pd.Series) -> pd.Series:
    """Entry/exit booleans -> stateful 0/1 position (entry wins if both fire)."""
    state = pd.Series(np.nan, index=entry.index)
    e = entry.fillna(False).astype(bool)
    x = exit_.fillna(False).astype(bool)
    state[x] = 0.0
    state[e] = 1.0
    return state.ffill().fillna(0.0)


def apply_atr_stop(df: pd.DataFrame, position: pd.Series, mult: float = 3.0, n: int = 14) -> pd.Series:
    """Chandelier-style trailing stop: exit when close < highest close since entry - mult*ATR.
    After a stop, stay flat until the base signal turns off and on again."""
    if not mult or mult <= 0:
        return position
    a = atr(df, n).to_numpy()
    close = df["Close"].to_numpy()
    base = position.to_numpy()
    out = np.zeros(len(base))
    in_pos, blocked, peak = False, False, 0.0
    for i in range(len(base)):
        if base[i] < 0.5:
            in_pos, blocked = False, False
            continue
        if blocked:
            continue
        if not in_pos:
            in_pos, peak = True, close[i]
        peak = max(peak, close[i])
        if not np.isnan(a[i]) and close[i] < peak - mult * a[i]:
            in_pos, blocked = False, True
            continue
        out[i] = 1.0
    return pd.Series(out, index=position.index)


# ---------------------------------------------------------------- strategies
def sma_crossover(df, fast=50, slow=200, stop=0.0):
    if fast >= slow:
        return pd.Series(0.0, index=df.index)
    f, s = sma(df["Close"], fast), sma(df["Close"], slow)
    pos = (f > s).astype(float).where(s.notna(), 0.0)
    return apply_atr_stop(df, pos, stop)


def ema_crossover(df, fast=12, slow=26, stop=0.0):
    if fast >= slow:
        return pd.Series(0.0, index=df.index)
    f, s = ema(df["Close"], fast), ema(df["Close"], slow)
    pos = (f > s).astype(float).where(s.notna(), 0.0)
    return apply_atr_stop(df, pos, stop)


def rsi_mean_reversion(df, n=14, low=30, high=70, stop=0.0):
    r = rsi(df["Close"], n)
    return apply_atr_stop(df, hold_state(r < low, r > high), stop)


def macd_trend(df, fast=12, slow=26, signal=9, stop=0.0):
    if fast >= slow:
        return pd.Series(0.0, index=df.index)
    m = macd(df["Close"], fast, slow, signal)
    pos = (m["MACD"] > m["MACD_Signal"]).astype(float).where(m["MACD_Signal"].notna(), 0.0)
    return apply_atr_stop(df, pos, stop)


def bollinger_reversion(df, n=20, k=2.0, stop=0.0):
    b = bollinger(df["Close"], n, k)
    return apply_atr_stop(df, hold_state(df["Close"] < b["BB_Lower"], df["Close"] > b["BB_Mid"]), stop)


def donchian_breakout(df, entry=20, exit=10, stop=0.0):
    """Turtle-style channel breakout: buy a new N-day high, sell a new M-day low."""
    up = donchian(df, entry)["DC_Upper"]
    lo = donchian(df, exit)["DC_Lower"]
    return apply_atr_stop(df, hold_state(df["Close"] > up, df["Close"] < lo), stop)


def keltner_breakout(df, n=20, k=2.0, stop=0.0):
    kc = keltner(df, n, k)
    return apply_atr_stop(df, hold_state(df["Close"] > kc["KC_Upper"], df["Close"] < kc["KC_Mid"]), stop)


def stochastic_reversal(df, n=14, low=20, high=80, stop=0.0):
    st = stochastic(df, n)
    k, d = st["STOCH_K"], st["STOCH_D"]
    entry = (k > d) & (k.shift(1) <= d.shift(1)) & (k < low + 10)
    exit_ = (k > high) | ((k < d) & (k.shift(1) >= d.shift(1)) & (k > high - 10))
    return apply_atr_stop(df, hold_state(entry, exit_), stop)


def adx_trend(df, n=14, threshold=25, stop=0.0):
    a = adx(df, n)
    entry = (a["ADX"] > threshold) & (a["PLUS_DI"] > a["MINUS_DI"])
    exit_ = a["MINUS_DI"] > a["PLUS_DI"]
    return apply_atr_stop(df, hold_state(entry, exit_), stop)


def confluence(df, trend=100, rsi_n=14, rsi_max=65, stop=3.0):
    """Multi-indicator: long-term trend filter + MACD momentum + RSI not overbought, with ATR stop."""
    c = df["Close"]
    trend_ok = c > sma(c, trend)
    m = macd(c)
    mom_ok = m["MACD"] > m["MACD_Signal"]
    r = rsi(c, rsi_n)
    entry = trend_ok & mom_ok & (r < rsi_max)
    exit_ = (~trend_ok) | ((m["MACD"] < m["MACD_Signal"]) & (r > 70))
    return apply_atr_stop(df, hold_state(entry, exit_), stop)


@dataclass
class Strategy:
    fn: Callable
    defaults: dict = field(default_factory=dict)
    grid: dict = field(default_factory=dict)
    kind: str = "trend"

    def __call__(self, df, **params):
        p = {**self.defaults, **params}
        return self.fn(df, **p)


STRATEGIES: dict[str, Strategy] = {
    "SMA Crossover": Strategy(sma_crossover, {"fast": 50, "slow": 200},
                              {"fast": [10, 20, 50], "slow": [50, 100, 200], "stop": [0, 3]}),
    "EMA Crossover": Strategy(ema_crossover, {"fast": 12, "slow": 26},
                              {"fast": [8, 12, 20], "slow": [26, 50, 100], "stop": [0, 3]}),
    "MACD Trend": Strategy(macd_trend, {}, {"fast": [8, 12], "slow": [26, 34], "signal": [9], "stop": [0, 3]}),
    "Donchian Breakout": Strategy(donchian_breakout, {"entry": 20, "exit": 10},
                                  {"entry": [20, 55], "exit": [10, 20], "stop": [0, 2, 3]}),
    "Keltner Breakout": Strategy(keltner_breakout, {}, {"n": [20, 50], "k": [1.5, 2.0], "stop": [0, 3]}),
    "ADX Trend": Strategy(adx_trend, {}, {"n": [14], "threshold": [20, 25, 30], "stop": [0, 3]}),
    "RSI Mean Reversion": Strategy(rsi_mean_reversion, {}, {"n": [7, 14], "low": [25, 30, 35], "high": [65, 70]},
                                   "reversion"),
    "Bollinger Reversion": Strategy(bollinger_reversion, {}, {"n": [20, 30], "k": [1.5, 2.0, 2.5]}, "reversion"),
    "Stochastic Reversal": Strategy(stochastic_reversal, {}, {"n": [14], "low": [20, 30], "high": [70, 80]},
                                    "reversion"),
    "Confluence (multi)": Strategy(confluence, {}, {"trend": [50, 100, 200], "rsi_max": [60, 70], "stop": [2, 3, 4]}),
}


def _ml(df, horizon=5, threshold=0.55, stop=0.0):
    from .ml import ml_strategy
    return ml_strategy(df, horizon, threshold, stop)


STRATEGIES["AI Model (logistic)"] = Strategy(_ml, {"horizon": 5, "threshold": 0.55},
                                             {"horizon": [1, 5, 10], "threshold": [0.52, 0.56], "stop": [0, 3]})

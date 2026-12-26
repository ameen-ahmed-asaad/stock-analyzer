"""Technical indicators implemented with pandas (no TA-Lib needed)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=n).mean()


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    """Wilder's RSI."""
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    avg_loss = loss.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rs = avg_gain / avg_loss
    out = 100 - 100 / (1 + rs)
    out = out.where(avg_loss != 0, 100.0)
    return out.where(avg_gain.notna())


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    line = ema(close, fast) - ema(close, slow)
    sig = line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    return pd.DataFrame({"MACD": line, "MACD_Signal": sig, "MACD_Hist": line - sig})


def bollinger(close: pd.Series, n: int = 20, k: float = 2.0) -> pd.DataFrame:
    mid = sma(close, n)
    std = close.rolling(n, min_periods=n).std(ddof=0)
    return pd.DataFrame({"BB_Mid": mid, "BB_Upper": mid + k * std, "BB_Lower": mid - k * std})


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    prev_close = df["Close"].shift(1)
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - prev_close).abs(), (df["Low"] - prev_close).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def donchian(df: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    """Highest high / lowest low of the PREVIOUS n bars (so a close above Upper is a true breakout)."""
    up = df["High"].rolling(n, min_periods=n).max().shift(1)
    lo = df["Low"].rolling(n, min_periods=n).min().shift(1)
    return pd.DataFrame({"DC_Upper": up, "DC_Lower": lo, "DC_Mid": (up + lo) / 2})


def keltner(df: pd.DataFrame, n: int = 20, k: float = 2.0, atr_n: int = 10) -> pd.DataFrame:
    mid = ema(df["Close"], n)
    a = atr(df, atr_n)
    return pd.DataFrame({"KC_Mid": mid, "KC_Upper": mid + k * a, "KC_Lower": mid - k * a})


def stochastic(df: pd.DataFrame, n: int = 14, d: int = 3) -> pd.DataFrame:
    hh = df["High"].rolling(n, min_periods=n).max()
    ll = df["Low"].rolling(n, min_periods=n).min()
    rng = (hh - ll).replace(0, np.nan)
    k = 100 * (df["Close"] - ll) / rng
    return pd.DataFrame({"STOCH_K": k, "STOCH_D": k.rolling(d, min_periods=d).mean()})


def williams_r(df: pd.DataFrame, n: int = 14) -> pd.Series:
    hh = df["High"].rolling(n, min_periods=n).max()
    ll = df["Low"].rolling(n, min_periods=n).min()
    return -100 * (hh - df["Close"]) / (hh - ll).replace(0, np.nan)


def cci(df: pd.DataFrame, n: int = 20) -> pd.Series:
    tp = (df["High"] + df["Low"] + df["Close"]) / 3
    ma = tp.rolling(n, min_periods=n).mean()
    md = tp.rolling(n, min_periods=n).apply(lambda x: np.mean(np.abs(x - x.mean())), raw=True)
    return (tp - ma) / (0.015 * md.replace(0, np.nan))


def adx(df: pd.DataFrame, n: int = 14) -> pd.DataFrame:
    """Wilder's ADX with +DI / -DI."""
    up = df["High"].diff()
    down = -df["Low"].diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=df.index)
    tr_ = atr(df, n)
    plus_di = 100 * plus_dm.ewm(alpha=1 / n, adjust=False, min_periods=n).mean() / tr_
    minus_di = 100 * minus_dm.ewm(alpha=1 / n, adjust=False, min_periods=n).mean() / tr_
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return pd.DataFrame({"ADX": dx.ewm(alpha=1 / n, adjust=False, min_periods=n).mean(),
                         "PLUS_DI": plus_di, "MINUS_DI": minus_di})


def obv(df: pd.DataFrame) -> pd.Series:
    direction = np.sign(df["Close"].diff()).fillna(0)
    return (direction * df["Volume"]).cumsum()


def add_all(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with every indicator column added."""
    out = df.copy()
    c = out["Close"]
    out["SMA20"], out["SMA50"], out["SMA200"] = sma(c, 20), sma(c, 50), sma(c, 200)
    out["EMA12"], out["EMA26"] = ema(c, 12), ema(c, 26)
    out["RSI14"] = rsi(c, 14)
    out = out.join(macd(c)).join(bollinger(c))
    out["ATR14"] = atr(out, 14)
    out = out.join(donchian(out, 20)).join(keltner(out)).join(stochastic(out)).join(adx(out))
    out["WILLR14"] = williams_r(out)
    out["CCI20"] = cci(out)
    out["OBV"] = obv(out)
    out["Return"] = c.pct_change()
    out["Volatility20"] = out["Return"].rolling(20).std() * np.sqrt(252)
    return out

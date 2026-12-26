"""Price data loading: Yahoo Finance (via yfinance) with a local CSV cache,
plus a deterministic synthetic generator for offline use and testing."""
from __future__ import annotations

import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data_cache")
REQUIRED = ["Open", "High", "Low", "Close", "Volume"]
CRYPTO_QUOTES = ("-USD", "-USDT", "-EUR", "-BTC", "-ETH")
PERIOD_DAYS = {"1y": 365, "2y": 730, "3y": 1095, "5y": 1825, "10y": 3650, "max": 3650}

PRESETS = {
    "stocks": ["AAPL", "MSFT", "NVDA", "TSLA", "SPY"],
    "crypto": ["BTC-USD", "ETH-USD", "SOL-USD", "BNB-USD", "XRP-USD"],
    "gulf": ["2222.SR", "1120.SR", "2010.SR", "7010.SR"],
    "etf": ["SPY", "QQQ", "GLD", "TLT", "IWM"],
}


def is_crypto(ticker: str) -> bool:
    t = ticker.upper()
    return t.endswith(CRYPTO_QUOTES)


def periods_per_year(df: pd.DataFrame) -> int:
    """365 for markets that trade every day (crypto), 252 for exchange-traded assets."""
    if len(df) < 10:
        return 252
    weekend_share = (pd.DatetimeIndex(df.index).dayofweek >= 5).mean()
    return 365 if weekend_share > 0.15 else 252


def _cache_path(ticker: str, period: str) -> str:
    safe = ticker.replace("/", "_").replace("^", "IDX_").upper()
    return os.path.join(CACHE_DIR, f"{safe}_{period}.csv")


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):  # newer yfinance returns (field, ticker)
        df.columns = df.columns.get_level_values(0)
    df = df[[c for c in REQUIRED if c in df.columns]].copy()
    missing = set(REQUIRED) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    df.index = pd.to_datetime(df.index).tz_localize(None) if getattr(df.index, "tz", None) else pd.to_datetime(df.index)
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]
    df = df.dropna(subset=["Close"])
    for col in ("Open", "High", "Low"):
        df[col] = df[col].fillna(df["Close"])
    df["Volume"] = df["Volume"].fillna(0)
    return df


def synthetic_prices(ticker: str = "DEMO", days: int = 750, seed: int | None = None,
                     start_price: float = 100.0, drift: float | None = None, vol: float | None = None,
                     crypto: bool | None = None) -> pd.DataFrame:
    """Regime-switching GBM OHLCV data (trending and choppy phases, like real markets).
    Deterministic per ticker unless seed given. Crypto: daily calendar, higher volatility."""
    if seed is None:
        seed = sum(ord(c) * (i + 1) for i, c in enumerate(ticker.upper()))
    crypto = is_crypto(ticker) if crypto is None else crypto
    drift = (0.35 if crypto else 0.08) if drift is None else drift
    vol = (0.65 if crypto else 0.25) if vol is None else vol
    rng = np.random.default_rng(seed)
    ppy = 365 if crypto else 252
    dt = 1 / ppy
    # regimes: each lasts ~60-200 days with its own drift multiplier
    mult = np.empty(days)
    i = 0
    while i < days:
        n = int(rng.integers(60, 200))
        mult[i:i + n] = rng.choice([-1.5, -0.5, 0.5, 1.5, 2.5])
        i += n
    mu = drift * mult
    rets = rng.normal((mu - 0.5 * vol**2) * dt, vol * np.sqrt(dt), days)
    close = start_price * np.exp(np.cumsum(rets))
    open_ = np.concatenate([[start_price], close[:-1]]) * (1 + rng.normal(0, 0.002, days))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.008, days)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.008, days)))
    volume = rng.integers(1_000_000, 10_000_000, days)
    end = datetime.today().date()
    idx = pd.date_range(end=end, periods=days, freq="D") if crypto else pd.bdate_range(end=end, periods=days)
    return pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume}, index=idx)


COLUMN_ALIASES = {
    "open": "Open", "high": "High", "low": "Low", "close": "Close", "adj close": "Close",
    "adj_close": "Close", "adjusted": "Close", "price": "Close", "last": "Close", "volume": "Volume", "vol": "Volume",
}


def load_csv(path: str) -> pd.DataFrame:
    """Load any daily OHLCV CSV (Yahoo, Stooq, TradingView, Investing exports...).
    Needs a date column and at least a close/price column; missing O/H/L become Close."""
    raw = pd.read_csv(path)
    date_col = next((c for c in raw.columns if c.strip().lower() in ("date", "datetime", "time", "timestamp")), raw.columns[0])
    raw[date_col] = pd.to_datetime(raw[date_col], errors="coerce")
    raw = raw.dropna(subset=[date_col]).set_index(date_col)
    cols = {}
    for c in raw.columns:
        key = c.strip().lower()
        key = key.split(".")[-1] if "." in key else key  # e.g. AAPL.Close
        if key in COLUMN_ALIASES and COLUMN_ALIASES[key] not in cols.values():
            cols[c] = COLUMN_ALIASES[key]
    df = raw.rename(columns=cols)
    if "Close" not in df:
        raise ValueError(f"{path}: no Close/Price column found (columns: {list(raw.columns)})")
    for c in ("Open", "High", "Low"):
        if c not in df:
            df[c] = df["Close"]
    if "Volume" not in df:
        df["Volume"] = 0
    for c in REQUIRED:
        df[c] = pd.to_numeric(df[c].astype(str).str.replace(",", ""), errors="coerce")
    return _clean(df)


def stooq_symbol(ticker: str) -> str | None:
    t = ticker.upper()
    if is_crypto(t):
        return t.replace("-", "").lower()          # BTC-USD -> btcusd
    if t.isalpha() and len(t) <= 5:
        return f"{t.lower()}.us"                  # AAPL -> aapl.us
    return None


def _from_stooq(ticker: str, period: str) -> pd.DataFrame | None:
    sym = stooq_symbol(ticker)
    if not sym:
        return None
    df = pd.read_csv(f"https://stooq.com/q/d/l/?s={sym}&i=d")
    if "Close" not in df or len(df) < 50:
        return None
    df = _clean(df.set_index(pd.to_datetime(df["Date"])).drop(columns=["Date"]))
    days = PERIOD_DAYS.get(period)
    if period != "max" and days:
        df = df[df.index >= df.index[-1] - pd.Timedelta(days=days)]
    return df


def load_prices(ticker: str, period: str = "3y", use_cache: bool = True, max_cache_age_hours: float = 12,
                offline: bool = False) -> tuple[pd.DataFrame, str]:
    """Return (dataframe, source) where source is 'csv', 'yahoo', 'binance', 'stooq', 'cache' or 'synthetic'.
    `ticker` may also be a path to a CSV file with Date,Open,High,Low,Close[,Volume] columns."""
    if ticker.lower().endswith(".csv") and os.path.exists(ticker):
        raw = pd.read_csv(ticker)
        date_col = next((c for c in raw.columns if c.lower() in ("date", "datetime", "time")), raw.columns[0])
        raw.index = pd.to_datetime(raw[date_col])
        raw.columns = [c.capitalize() for c in raw.columns]
        if "Volume" not in raw:
            raw["Volume"] = 0.0
        for col in ("Open", "High", "Low"):
            if col not in raw:
                raw[col] = raw["Close"]
        return _clean(raw), "csv"
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = _cache_path(ticker, period)

    if use_cache and os.path.exists(path):
        age = datetime.now() - datetime.fromtimestamp(os.path.getmtime(path))
        if offline or age < timedelta(hours=max_cache_age_hours):
            return _clean(pd.read_csv(path, index_col=0, parse_dates=True)), "cache"

    if not offline:
        try:
            import yfinance as yf
            df = yf.download(ticker, period=period, interval="1d", auto_adjust=True, progress=False, threads=False)
            if df is not None and len(df) > 50:
                df = _clean(df)
                df.to_csv(path)
                return df, "yahoo"
        except Exception as exc:  # network blocked, bad ticker, API change...
            print(f"[data] Yahoo download failed for {ticker}: {exc}")
        from .sources import from_binance, from_stooq
        for name, fn in (("binance", from_binance), ("stooq", from_stooq)):
            alt = fn(ticker, period)
            if alt is not None and len(alt) > 50:
                alt = _clean(alt)
                alt.to_csv(path)
                return alt, name
        try:
            df = _from_stooq(ticker, period)
            if df is not None:
                df.to_csv(path)
                return df, "stooq"
        except Exception as exc:
            print(f"[data] Stooq download failed for {ticker}: {exc}")
        if use_cache and os.path.exists(path):
            return _clean(pd.read_csv(path, index_col=0, parse_dates=True)), "cache"

    cal_days = PERIOD_DAYS.get(period, 1095)
    days = cal_days if is_crypto(ticker) else int(cal_days * 252 / 365)
    return synthetic_prices(ticker, days=days), "synthetic"

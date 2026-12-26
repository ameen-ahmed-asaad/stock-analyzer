"""Backup price sources used when Yahoo Finance fails. Standard library only (urllib)."""
from __future__ import annotations

import io
import json
import time
import urllib.request
from datetime import datetime, timedelta, timezone

import pandas as pd

UA = {"User-Agent": "Mozilla/5.0 (StockAnalyzer educational tool)"}
DAYS = {"1y": 365, "2y": 730, "3y": 1095, "5y": 1825, "10y": 3650, "max": 3650}


def _get(url: str, timeout: float = 12) -> bytes:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def binance_symbol(ticker: str) -> str | None:
    t = ticker.upper()
    for quote, bq in (("-USDT", "USDT"), ("-USD", "USDT"), ("-BTC", "BTC"), ("-ETH", "ETH"), ("-EUR", "EUR")):
        if t.endswith(quote):
            return t[: -len(quote)] + bq
    return None


def from_binance(ticker: str, period: str = "5y") -> pd.DataFrame | None:
    sym = binance_symbol(ticker)
    if not sym:
        return None
    start = int((datetime.now(timezone.utc) - timedelta(days=DAYS.get(period, 1825))).timestamp() * 1000)
    rows = []
    for host in ("https://data-api.binance.vision", "https://api.binance.com"):
        try:
            cursor, rows = start, []
            while True:
                url = f"{host}/api/v3/klines?symbol={sym}&interval=1d&limit=1000&startTime={cursor}"
                batch = json.loads(_get(url))
                if not batch:
                    break
                rows += batch
                if len(batch) < 1000:
                    break
                cursor = batch[-1][0] + 86_400_000
                time.sleep(0.2)
            if rows:
                break
        except Exception as exc:
            print(f"[data] Binance ({host}) failed for {sym}: {exc}")
    if not rows:
        return None
    df = pd.DataFrame(rows).iloc[:, :6]
    df.columns = ["t", "Open", "High", "Low", "Close", "Volume"]
    df.index = pd.to_datetime(df["t"], unit="ms").dt.normalize()
    return df.drop(columns="t").astype(float)


def stooq_symbol(ticker: str) -> str | None:
    t = ticker.lower()
    if t.startswith("^") or "=" in t:
        return None
    if "." in t:  # foreign exchanges: only a few map cleanly
        base, suffix = t.rsplit(".", 1)
        return {"l": f"{base}.uk", "de": f"{base}.de", "t": f"{base}.jp"}.get(suffix)
    return f"{t.replace('-', '.')}.us"


def from_stooq(ticker: str, period: str = "5y") -> pd.DataFrame | None:
    sym = stooq_symbol(ticker)
    if not sym:
        return None
    try:
        raw = _get(f"https://stooq.com/q/d/l/?s={sym}&i=d")
        df = pd.read_csv(io.BytesIO(raw))
        if "Close" not in df.columns or df.empty:
            return None
        df.index = pd.to_datetime(df["Date"])
        df = df[["Open", "High", "Low", "Close"] + (["Volume"] if "Volume" in df else [])]
        if "Volume" not in df:
            df["Volume"] = 0.0
        cutoff = df.index.max() - timedelta(days=DAYS.get(period, 1825))
        return df[df.index >= cutoff].astype(float)
    except Exception as exc:
        print(f"[data] Stooq failed for {ticker}: {exc}")
        return None


def quality_report(df: pd.DataFrame, crypto: bool) -> dict:
    """Simple data health checks shown in the report."""
    issues = []
    idx = pd.DatetimeIndex(df.index)
    gaps = idx.to_series().diff().dt.days
    max_gap = int(gaps.max()) if len(gaps) > 1 else 0
    allowed = 3 if crypto else 5
    if max_gap > allowed:
        issues.append(f"Largest gap between bars: {max_gap} days (on {gaps.idxmax().date()}).")
    r = df["Close"].pct_change().abs()
    big = r[r > (0.4 if crypto else 0.25)]
    if len(big):
        issues.append(f"{len(big)} extreme one-day move(s) > {'40' if crypto else '25'}% "
                      f"(e.g. {big.index[0].date()}): check for splits or bad ticks.")
    flat = (df["Close"].diff() == 0).rolling(5).sum().max()
    if flat and flat >= 5:
        issues.append("Price unchanged for 5+ bars in a row somewhere (stale data?).")
    bad = ((df["High"] < df["Low"]) | (df["Close"] > df["High"] * 1.001) | (df["Close"] < df["Low"] * 0.999)).sum()
    if bad:
        issues.append(f"{int(bad)} bar(s) with inconsistent OHLC values.")
    stale_days = (pd.Timestamp.today().normalize() - idx.max()).days
    if stale_days > (3 if crypto else 5):
        issues.append(f"Last bar is {stale_days} days old.")
    return {"bars": len(df), "first": idx.min().date().isoformat(), "last": idx.max().date().isoformat(),
            "issues": issues, "ok": not issues}

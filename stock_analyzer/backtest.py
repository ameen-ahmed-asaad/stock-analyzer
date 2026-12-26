"""Vectorised long-only backtester with transaction costs and standard metrics.
Annualisation adapts automatically: 252 periods/year for stocks, 365 for crypto."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data import periods_per_year


@dataclass
class BacktestResult:
    name: str
    equity: pd.Series
    position: pd.Series
    metrics: dict = field(default_factory=dict)
    trades: pd.DataFrame = field(default_factory=pd.DataFrame)
    returns: pd.Series = field(default_factory=pd.Series)
    params: dict = field(default_factory=dict)


def max_drawdown(equity: pd.Series) -> float:
    peak = equity.cummax()
    return float((equity / peak - 1).min())


def compute_metrics(returns: pd.Series, equity: pd.Series, position: pd.Series | None = None,
                    ppy: int = 252) -> dict:
    returns = returns.fillna(0)
    years = max(len(returns) / ppy, 1e-9)
    ratio = float(equity.iloc[-1] / equity.iloc[0])
    total = ratio - 1
    cagr = float(ratio ** (1 / years) - 1) if ratio > 0 else -1.0
    std = returns.std()
    vol = float(std * np.sqrt(ppy)) if std == std else 0.0
    sharpe = float(returns.mean() / std * np.sqrt(ppy)) if std and std > 0 else 0.0
    downside = returns[returns < 0].std()
    sortino = float(returns.mean() / downside * np.sqrt(ppy)) if downside and downside > 0 else 0.0
    mdd = max_drawdown(equity)
    m = {
        "Total Return": float(total),
        "CAGR": cagr,
        "Volatility": vol,
        "Sharpe": sharpe,
        "Sortino": sortino,
        "Max Drawdown": mdd,
        "Calmar": float(cagr / abs(mdd)) if mdd < 0 else 0.0,
    }
    if position is not None:
        m["Exposure"] = float(position.abs().mean())
    return m


def _trades(close: pd.Series, held: pd.Series) -> pd.DataFrame:
    """A trade = a run of bars with the same direction (long or short), any size.
    Entry at the close before holding starts, exit at the close where holding ends."""
    sign = np.sign(held.to_numpy())
    rows, i, n = [], 0, len(sign)
    idx = close.index
    while i < n:
        if sign[i] == 0:
            i += 1
            continue
        d, j = sign[i], i
        while j + 1 < n and sign[j + 1] == d:
            j += 1
        ent = idx[i - 1] if i > 0 else idx[i]
        is_open = j == n - 1
        ex = idx[j]
        ret = d * (close[ex] / close[ent] - 1)
        rows.append({"Side": "Long" if d > 0 else "Short", "Entry": ent, "Exit": "open" if is_open else ex,
                     "Entry Price": float(close[ent]), "Exit Price": float(close[ex]),
                     "Return": float(ret), "Bars": int(j - i + 1)})
        i = j + 1
    return pd.DataFrame(rows)


def run_backtest(df: pd.DataFrame, position: pd.Series, name: str = "Strategy",
                 initial_capital: float = 10_000.0, fee: float = 0.001, ppy: int | None = None,
                 params: dict | None = None) -> BacktestResult:
    """position[t] (decided at close t) is held during t+1 -> no look-ahead.
    fee is charged on every change in position (0.001 = 0.1%)."""
    ppy = ppy or periods_per_year(df)
    position = position.reindex(df.index).fillna(0).clip(-1, 1)
    held = position.shift(1).fillna(0)
    mkt = df["Close"].pct_change().fillna(0)
    costs = held.diff().abs().fillna(held.abs()) * fee  # pays on size changes too
    strat = held * mkt - costs
    equity = initial_capital * (1 + strat).cumprod()
    metrics = compute_metrics(strat, equity, held, ppy)
    trades = _trades(df["Close"], held)
    metrics["Trades"] = int(len(trades))
    metrics["Win Rate"] = float((trades["Return"] > 0).mean()) if len(trades) else 0.0
    if len(trades):
        wins = trades.loc[trades["Return"] > 0, "Return"].sum()
        losses = -trades.loc[trades["Return"] < 0, "Return"].sum()
        metrics["Profit Factor"] = float(wins / losses) if losses > 0 else float(wins > 0) * 99.0
        metrics["Avg Trade"] = float(trades["Return"].mean())
    else:
        metrics["Profit Factor"] = 0.0
        metrics["Avg Trade"] = 0.0
    metrics["Final Equity"] = float(equity.iloc[-1])
    return BacktestResult(name, equity, held, metrics, trades, strat, params or {})


def buy_and_hold(df: pd.DataFrame, initial_capital: float = 10_000.0) -> BacktestResult:
    pos = pd.Series(1.0, index=df.index)
    return run_backtest(df, pos, "Buy & Hold", initial_capital, fee=0.0)

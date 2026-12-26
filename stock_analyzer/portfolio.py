"""Portfolio mode: combine every asset into one risk-balanced portfolio, honestly.

Per asset we use an EQUAL-WEIGHT ENSEMBLE of all strategies' walk-forward (unseen-data) returns.
We deliberately do NOT pick "the best strategy" per asset, because choosing the winner after seeing
the results is itself a form of peeking. Across assets, weights are inverse to each sleeve's
recent volatility (risk parity), using only past data, rebalanced every `rebalance` bars.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .backtest import compute_metrics


def _align(series: dict[str, pd.Series]) -> pd.DataFrame:
    df = pd.DataFrame(series)
    return df.sort_index().fillna(0.0)  # non-trading days (stocks on weekends) = 0 return


def risk_parity(returns: pd.DataFrame, lookback: int = 60, rebalance: int = 21) -> pd.DataFrame:
    vol = returns.rolling(lookback, min_periods=20).std().shift(1)  # only past data
    inv = 1 / vol.replace(0, np.nan)
    w = inv.div(inv.sum(axis=1), axis=0)
    w = w.iloc[::rebalance].reindex(returns.index).ffill()
    eq = pd.DataFrame(1 / returns.shape[1], index=returns.index, columns=returns.columns)
    return w.fillna(eq)


def build_portfolio(items: list[dict], capital: float = 10_000.0) -> dict | None:
    sleeves, closes = {}, {}
    for it in items:
        wfs = it.get("wf") or []
        if not wfs:
            continue
        ens = pd.concat([w.oos_returns for w in wfs], axis=1).mean(axis=1)
        sleeves[it["ticker"]] = ens
        closes[it["ticker"]] = it["ind"]["Close"]
    if len(sleeves) < 2:
        return None
    R = _align(sleeves)
    start = max(s.index.min() for s in sleeves.values())
    R = R[R.index >= start]
    W = risk_parity(R)
    port = (W * R).sum(axis=1)
    ppy = 365 if (pd.DatetimeIndex(R.index).dayofweek >= 5).mean() > 0.15 else 252
    eq = capital * (1 + port).cumprod()

    mkt = _align({t: c.pct_change() for t, c in closes.items()})
    mkt = mkt[mkt.index >= start].reindex(R.index).fillna(0)
    bh = (mkt.mean(axis=1))
    bh_eq = capital * (1 + bh).cumprod()

    asset_rets = _align({t: c.pct_change() for t, c in closes.items()}).iloc[1:]
    corr = asset_rets.corr()
    return {
        "equity": eq, "bh_equity": bh_eq, "weights": W,
        "metrics": compute_metrics(port, eq, None, ppy),
        "bh_metrics": compute_metrics(bh, bh_eq, None, ppy),
        "corr": corr,
        "avg_weights": W.mean().sort_values(ascending=False),
    }

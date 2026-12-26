"""Parameter search and walk-forward testing.

Why walk-forward? Picking the best settings on ALL history and then reporting that result is
"curve fitting": it looks great but says nothing about the future. Walk-forward repeatedly
  1. optimises on a TRAIN window (the past),
  2. trades the chosen settings on the next TEST window it has never seen,
  3. rolls forward and repeats.
Only the stitched TEST periods count. If out-of-sample results collapse compared with
in-sample, the strategy was memorising noise.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .backtest import compute_metrics, run_backtest
from .data import periods_per_year
from .strategies import Strategy


def param_combos(grid: dict) -> list[dict]:
    if not grid:
        return [{}]
    keys = list(grid)
    return [dict(zip(keys, vals)) for vals in itertools.product(*(grid[k] for k in keys))]


def _score(metrics: dict, objective: str, min_trades: int) -> float:
    if metrics.get("Trades", 0) < min_trades:
        return -np.inf
    if objective == "Calmar":
        return metrics["Calmar"]
    if objective == "Total Return":
        return metrics["Total Return"]
    return metrics["Sharpe"]


def grid_search(df: pd.DataFrame, strategy: Strategy, objective: str = "Sharpe", fee: float = 0.001,
                min_trades: int = 3, positions_cache: dict | None = None,
                window: slice | None = None) -> pd.DataFrame:
    """Evaluate every parameter combo. Positions are computed on the FULL history (all indicators
    are causal, so this equals computing them bar by bar) and only the `window` rows are scored."""
    rows = []
    for params in param_combos(strategy.grid):
        key = tuple(sorted(params.items()))
        if positions_cache is not None and key in positions_cache:
            pos = positions_cache[key]
        else:
            pos = strategy(df, **params)
            if positions_cache is not None:
                positions_cache[key] = pos
        sub = df.iloc[window] if window is not None else df
        r = run_backtest(sub, pos.reindex(sub.index), fee=fee)
        rows.append({**params, **r.metrics, "_score": _score(r.metrics, objective, min_trades),
                     "_key": key})
    out = pd.DataFrame(rows).sort_values("_score", ascending=False, kind="stable").reset_index(drop=True)
    return out


@dataclass
class WalkForwardResult:
    name: str
    oos_equity: pd.Series
    oos_returns: pd.Series
    oos_position: pd.Series
    windows: pd.DataFrame
    oos_metrics: dict
    is_metrics: dict
    stability: float  # share of windows where the out-of-sample Sharpe was > 0
    last_params: dict = None  # settings chosen on the most recent training window (used for live signals)
    oos_trades: int = 0


def walk_forward(df: pd.DataFrame, strategy: Strategy, name: str = "Strategy", train: int | None = None,
                 test: int | None = None, objective: str = "Sharpe", fee: float = 0.001,
                 capital: float = 10_000.0, warmup: int = 200) -> WalkForwardResult | None:
    ppy = periods_per_year(df)
    train = train or 2 * ppy          # 2 years of training
    test = test or ppy // 2           # 6 months of unseen trading
    start = warmup
    if len(df) < start + train + test // 2:
        return None
    cache: dict = {}
    pieces_ret, pieces_pos, rows, is_sharpes = [], [], [], []
    params = {}
    t0 = start
    while t0 + train < len(df):
        tr = slice(t0, t0 + train)
        te = slice(t0 + train, min(t0 + train + test, len(df)))
        if te.stop - te.start < 10:
            break
        ranking = grid_search(df, strategy, objective, fee, positions_cache=cache, window=tr)
        best = ranking.iloc[0]
        key = best["_key"]
        params = dict(key)
        pos = cache[key]
        # include the last training bar so a position carried into the test window is held on day 1
        test_df = df.iloc[te.start - 1:te.stop]
        r = run_backtest(test_df, pos.reindex(test_df.index), fee=fee, ppy=ppy)
        ret = r.returns.iloc[1:]
        pieces_ret.append(ret)
        pieces_pos.append(r.position.iloc[1:])
        is_sharpes.append(best["Sharpe"])
        rows.append({"Train from": df.index[tr.start].date(), "Train to": df.index[tr.stop - 1].date(),
                     "Test from": df.index[te.start].date(), "Test to": df.index[te.stop - 1].date(),
                     "Params": ", ".join(f"{k}={v}" for k, v in params.items()) or "default",
                     "IS Sharpe": float(best["Sharpe"]), "IS Return": float(best["Total Return"]),
                     "OOS Return": float((1 + ret).prod() - 1),
                     "OOS Sharpe": float(ret.mean() / ret.std() * np.sqrt(ppy)) if ret.std() > 0 else 0.0,
                     "Market Return": float(df["Close"].iloc[te.stop - 1] / df["Close"].iloc[te.start - 1] - 1)})
        t0 += test
    if not rows:
        return None
    oos_ret = pd.concat(pieces_ret)
    oos_pos = pd.concat(pieces_pos)
    oos_eq = capital * (1 + oos_ret).cumprod()
    oos_metrics = compute_metrics(oos_ret, oos_eq, oos_pos, ppy)
    windows = pd.DataFrame(rows)
    # settings for TODAY: optimise on the most recent `train` bars (same rule as every window)
    latest = grid_search(df, strategy, objective, fee, positions_cache=cache,
                         window=slice(max(start, len(df) - train), len(df)))
    last_params = dict(latest.iloc[0]["_key"])
    sign = np.sign(oos_pos.to_numpy())
    oos_trades = int(((sign != 0) & (np.r_[0, sign[:-1]] != sign)).sum())
    return WalkForwardResult(name, oos_eq, oos_ret, oos_pos, windows, oos_metrics,
                             {"Sharpe": float(np.mean(is_sharpes))},
                             float((windows["OOS Sharpe"] > 0).mean()), last_params, oos_trades)


def luck_test(df: pd.DataFrame, position: pd.Series, n: int = 300, fee: float = 0.001, seed: int = 7) -> dict:
    """'Was it skill or luck?' Shift the strategy's exact position pattern to random start dates
    (same exposure, same number and length of trades) and see how often random timing does as well.
    Returns the strategy's percentile among the random versions (higher = less likely to be luck)."""
    rng = np.random.default_rng(seed)
    pos = position.reindex(df.index).fillna(0).to_numpy()
    real = run_backtest(df, pd.Series(pos, index=df.index), fee=fee).metrics["Sharpe"]
    if pos.sum() == 0 or pos.sum() == len(pos):
        return {"real_sharpe": real, "percentile": float("nan"), "random_median": float("nan")}
    sims = []
    for _ in range(n):
        k = int(rng.integers(1, len(pos)))
        shifted = pd.Series(np.roll(pos, k), index=df.index)
        sims.append(run_backtest(df, shifted, fee=fee).metrics["Sharpe"])
    sims = np.array(sims)
    return {"real_sharpe": float(real), "percentile": float((sims < real).mean()),
            "random_median": float(np.median(sims))}

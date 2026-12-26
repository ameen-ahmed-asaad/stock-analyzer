"""Today's trading plan.

Strict selection rule: a strategy may vote only if it PASSED the unseen-data test for that asset:
  * unseen (walk-forward) Sharpe   >= min_sharpe
  * stability (share of +windows)   >= min_stability
  * luck test percentile            >= min_luck
  * at least min_trades trades on unseen data
Qualified strategies run with the settings chosen on the most recent training window.
Their positions are averaged (ensemble). If nothing qualifies -> stay in cash.
Across assets, sizes are scaled by inverse volatility (risk parity) and capped per asset.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from .data import periods_per_year
from .indicators import atr

DEFAULT_RULES = {"min_sharpe": 0.3, "min_stability": 0.5, "min_luck": 0.7, "min_trades": 3,
                 "max_weight": 0.4, "stop_atr": 3.0}


@dataclass
class Signal:
    ticker: str
    date: str
    close: float
    action: str                 # BUY / ADD / REDUCE / SELL / HOLD / STAY OUT
    exposure: float             # ensemble position for this asset, -1..1 (before portfolio scaling)
    target_weight: float = 0.0  # share of the whole account, after risk parity + cap
    stop: float | None = None
    voters: list = field(default_factory=list)
    rejected: int = 0
    reason: str = ""
    insider: str = ""

    def to_dict(self):
        return asdict(self)


def qualifies(w, luck: dict, rules: dict) -> tuple[bool, str]:
    m = w.oos_metrics
    lp = (luck or {}).get("percentile")
    checks = [
        (m["Sharpe"] >= rules["min_sharpe"], f"unseen Sharpe {m['Sharpe']:.2f} < {rules['min_sharpe']}"),
        (w.stability >= rules["min_stability"], f"stability {w.stability:.0%} < {rules['min_stability']:.0%}"),
        (lp is not None and lp == lp and lp >= rules["min_luck"], f"luck test {0 if lp is None or lp != lp else lp:.0%} < {rules['min_luck']:.0%}"),
        (w.oos_trades >= rules["min_trades"], f"only {w.oos_trades} unseen trades"),
    ]
    for ok, why in checks:
        if not ok:
            return False, why
    return True, "passed"


def asset_signal(ticker: str, df: pd.DataFrame, wfs: list, luck: dict, strategies: dict,
                 rules: dict | None = None) -> Signal:
    rules = {**DEFAULT_RULES, **(rules or {})}
    close = float(df["Close"].iloc[-1])
    date = df.index[-1].strftime("%Y-%m-%d")
    voters, today, yesterday, rejected = [], [], [], 0
    for w in wfs:
        ok, why = qualifies(w, luck.get(w.name), rules)
        if not ok:
            rejected += 1
            continue
        pos = strategies[w.name](df, **(w.last_params or {}))
        today.append(float(pos.iloc[-1]))
        yesterday.append(float(pos.iloc[-2]))
        voters.append({"strategy": w.name, "params": w.last_params, "position": round(float(pos.iloc[-1]), 2),
                       "unseen_sharpe": round(w.oos_metrics["Sharpe"], 2)})
    if not voters:
        return Signal(ticker, date, close, "STAY OUT", 0.0, rejected=rejected,
                      reason="No strategy passed the unseen-data test for this asset - stay in cash.")
    now, prev = float(np.mean(today)), float(np.mean(yesterday))
    if abs(now) < 1e-9 and abs(prev) < 1e-9:
        action = "STAY OUT"
    elif abs(prev) < 1e-9:
        action = "BUY" if now > 0 else "SELL SHORT"
    elif abs(now) < 1e-9:
        action = "SELL" if prev > 0 else "COVER"
    elif abs(now - prev) < 0.05:
        action = "HOLD"
    else:
        action = "ADD" if abs(now) > abs(prev) else "REDUCE"
    a = float(atr(df, 14).iloc[-1])
    stop = None
    if now > 0:
        stop = round(close - rules["stop_atr"] * a, 4)
    elif now < 0:
        stop = round(close + rules["stop_atr"] * a, 4)
    agree = sum(1 for v in voters if v["position"] != 0)
    reason = f"{len(voters)} strategy(ies) qualified, {agree} in the market today."
    return Signal(ticker, date, close, action, round(now, 3), stop=stop, voters=voters,
                  rejected=rejected, reason=reason)


def allocate(signals: list[Signal], prices: dict[str, pd.DataFrame], rules: dict | None = None) -> list[Signal]:
    """Risk-parity scaling across assets with a per-asset cap. Unused weight stays in cash."""
    rules = {**DEFAULT_RULES, **(rules or {})}
    vols = {}
    for s in signals:
        df = prices[s.ticker]
        r = df["Close"].pct_change().tail(60)
        vols[s.ticker] = float(r.std() * np.sqrt(periods_per_year(df))) or np.nan
    inv = {t: 1 / v for t, v in vols.items() if v and v == v}
    total = sum(inv.values()) or 1.0
    for s in signals:
        base = inv.get(s.ticker, 0) / total
        s.target_weight = float(np.clip(base * s.exposure, -rules["max_weight"], rules["max_weight"]))
        s.target_weight = round(s.target_weight, 4)
    return signals

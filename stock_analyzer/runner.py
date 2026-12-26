"""Daily run: analyse -> signals -> (optionally) rebalance the account -> log."""
from __future__ import annotations

import json
import os
from datetime import datetime

from .signals import allocate, asset_signal


def build_plan(items: list[dict], cfg: dict) -> list:
    sigs, prices = [], {}
    for it in items:
        df = it["prices"]
        sig = asset_signal(it["ticker"], df, it["wf"], it["luck"], it["strategies"], cfg.get("rules"))
        if it.get("insider"):
            sig.insider = it["insider"]["label"]
        sigs.append(sig)
        prices[it["ticker"]] = df
    return allocate(sigs, prices, cfg.get("rules"))


def rebalance(broker, plan, cfg: dict) -> list[dict]:
    """Move the account toward each signal's target weight. Also enforces stored stop-losses."""
    prices = {s.ticker: s.close for s in plan}
    fills = []
    # 1) stops first: if price crossed the stored stop, exit fully
    stops = broker.stops() if hasattr(broker, "stops") else {}
    for t, q in broker.positions().items():
        st, px = stops.get(t), prices.get(t)
        if st is None or px is None:
            continue
        if (q > 0 and px <= st) or (q < 0 and px >= st):
            fills.append(broker.submit(t, -q, px, note=f"stop-loss hit at {st}"))
    equity = broker.equity(prices)
    thr = cfg.get("rebalance_threshold", 0.02)
    # 2) sells before buys so cash is available
    orders = []
    for s in plan:
        cur_qty = broker.positions().get(s.ticker, 0.0)
        target_qty = equity * s.target_weight / s.close if s.close else 0.0
        diff_w = (target_qty - cur_qty) * s.close / equity if equity else 0
        if abs(diff_w) < thr and not (s.target_weight == 0 and cur_qty != 0):
            continue
        orders.append((target_qty - cur_qty, s))
    for qty, s in sorted(orders, key=lambda o: o[0]):
        f = broker.submit(s.ticker, qty, s.close, note=f"{s.action} -> target {s.target_weight:.1%}")
        if f:
            fills.append(f)
    for s in plan:
        if hasattr(broker, "set_stop"):
            broker.set_stop(s.ticker, s.stop if broker.positions().get(s.ticker) else None)
    if hasattr(broker, "record_equity"):
        broker.record_equity(datetime.now().strftime("%Y-%m-%d"), broker.equity(prices))
    broker.save()
    return [f for f in fills if f]


def write_log(plan, fills, broker, out_dir: str = "logs") -> str:
    os.makedirs(out_dir, exist_ok=True)
    prices = {s.ticker: s.close for s in plan}
    rec = {"run_at": datetime.now().isoformat(timespec="seconds"),
           "signals": [s.to_dict() for s in plan], "fills": fills,
           "account": {"cash": round(broker.cash(), 2), "positions": broker.positions(),
                       "equity": round(broker.equity(prices), 2)}}
    path = os.path.join(out_dir, f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
    with open(path, "w") as f:
        json.dump(rec, f, indent=2, default=str)
    return path

#!/usr/bin/env python3
"""Daily trading plan + PAPER account (fake money).

    python3 trade.py              # show today's plan only (nothing is executed)
    python3 trade.py --execute    # apply the plan to the paper account
    python3 trade.py --status     # show the paper account
    python3 trade.py --offline    # use cached / demo data

Settings live in config.json. Real platforms are NOT connected - see stock_analyzer/brokers/.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import main  # noqa: E402
from stock_analyzer.brokers import get_broker  # noqa: E402
from stock_analyzer.report import build_report  # noqa: E402
from stock_analyzer.portfolio import build_portfolio  # noqa: E402
from stock_analyzer.runner import build_plan, rebalance, write_log  # noqa: E402


def load_config(path):
    with open(path) as f:
        cfg = json.load(f)
    p = cfg.setdefault("paper", {})
    p["account_dir"] = os.path.join(HERE, p.get("account_dir", "paper_account"))
    return cfg


def show_status(broker, prices=None):
    pos = broker.positions()
    print(f"\nPaper account - cash ${broker.cash():,.2f}")
    if not pos:
        print("  no open positions")
    for t, q in pos.items():
        px = (prices or {}).get(t)
        val = f"  ~${q * px:,.2f}" if px else ""
        print(f"  {t:10s} {q:,.6f}{val}")
    if prices:
        print(f"  equity ${broker.equity(prices):,.2f}")
    hist = getattr(broker, "state", {}).get("history", [])
    if len(hist) > 1:
        print(f"  equity history: {hist[0]['date']} ${hist[0]['equity']:,.0f} -> {hist[-1]['date']} ${hist[-1]['equity']:,.0f}")


def main_cli(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(HERE, "config.json"))
    ap.add_argument("--execute", action="store_true", help="apply the plan to the paper account")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--reset", action="store_true", help="start the paper account over with starting_cash")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--no-report", action="store_true")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    broker = get_broker(cfg)
    if a.reset:
        broker.reset(cfg["paper"].get("starting_cash", 10_000))
        print(f"Paper account reset to ${cfg['paper'].get('starting_cash', 10_000):,.2f}")
        return 0
    if a.status:
        show_status(broker)
        return 0

    items = []
    for t in cfg["tickers"]:
        try:
            items.append(main.analyse(t, cfg.get("period", "5y"), a.offline, cfg["paper"].get("starting_cash", 10_000),
                                      cfg.get("fee", 0.001), True, cfg.get("objective", "Sharpe"),
                                      cfg.get("sizing", "vol"), cfg.get("short", False), cfg.get("target_vol", 0.2),
                                      not cfg.get("use_ai_model", True), cfg.get("insider", True),
                                      cfg.get("sec_contact") or None))
            print(f"analysed {t} ({items[-1]['source']})")
        except Exception as exc:
            print(f"[skip] {t}: {exc}")
    if not items:
        return 1
    plan = build_plan(items, cfg)

    print("\n================ TODAY'S PLAN ================")
    for s in plan:
        stop = f" stop {s.stop:,.2f}" if s.stop else ""
        print(f"{s.ticker:10s} {s.action:10s} weight {s.target_weight:6.1%}  close {s.close:,.2f}{stop}")
        print(f"           {s.reason}")
    cash_w = 1 - sum(abs(s.target_weight) for s in plan)
    print(f"{'CASH':10s} {'':10s} weight {cash_w:6.1%}")

    fills = []
    if a.execute:
        fills = rebalance(broker, plan, cfg)
        print(f"\nExecuted {len(fills)} paper order(s).")
        for f in fills:
            print(f"  {f['side']:4s} {f['ticker']:10s} {abs(f['qty']):,.6f} @ {f['price']:,.2f}  ({f['note']})")
    else:
        print("\n(plan only - run with --execute to apply it to the paper account)")
    show_status(broker, {s.ticker: s.close for s in plan})
    log = write_log(plan, fills, broker, os.path.join(HERE, "logs"))
    print(f"log: {log}")

    if not a.no_report:
        pf = build_portfolio(items) if len(items) > 1 else None
        path = build_report(items, os.path.join(HERE, "reports"), portfolio=pf, plan=plan,
                            settings=f"config.json | sizing {cfg.get('sizing')} | short {cfg.get('short')}")
        print(f"report: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main_cli())

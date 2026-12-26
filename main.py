#!/usr/bin/env python3
"""Market Analyzer CLI - stocks, ETFs and crypto.

Examples:
    python3 main.py                          # default: stocks preset
    python3 main.py --preset crypto          # BTC, ETH, SOL, BNB, XRP
    python3 main.py AAPL BTC-USD 2222.SR     # mix anything Yahoo Finance knows
    python3 main.py BTC-USD --period max     # all available history
    python3 main.py AAPL --quick             # skip walk-forward (faster)
    python3 main.py AAPL --offline           # no internet: cache or demo data
    python3 main.py sample_data/*.csv        # your own CSV files (Date,Open,High,Low,Close,Volume)
"""
from __future__ import annotations

import argparse
import warnings

warnings.filterwarnings("ignore", message=".*OpenSSL.*")  # harmless urllib3 notice on macOS system Python
import os
import sys
import time
import webbrowser

from stock_analyzer.analysis import snapshot
from stock_analyzer.backtest import buy_and_hold, run_backtest
from stock_analyzer.data import PRESETS, is_crypto, load_prices
from stock_analyzer.portfolio import build_portfolio
from stock_analyzer.risk import wrap
from stock_analyzer.sources import quality_report
from stock_analyzer.indicators import add_all
from stock_analyzer.optimize import luck_test, walk_forward
from stock_analyzer.report import build_report
from stock_analyzer.strategies import STRATEGIES

HERE = os.path.dirname(os.path.abspath(__file__))


def analyse(ticker, period, offline, capital, fee, do_wf=True, objective="Sharpe",
            sizing="full", short=False, target_vol=0.20, skip_ml=False, insider=True, sec_contact=None):
    df, source = load_prices(ticker, period=period, offline=offline)
    ind = add_all(df)
    strategies = {n: wrap(s, sizing, short, target_vol) for n, s in STRATEGIES.items()
                  if not (skip_ml and n.startswith("AI"))}
    results = [buy_and_hold(df, capital)]
    for name, strat in strategies.items():
        results.append(run_backtest(df, strat(df), name, capital, fee))

    wfs, luck = [], {}
    if do_wf:
        for name, strat in strategies.items():
            w = walk_forward(df, strat, name, objective=objective, fee=fee, capital=capital)
            if w is not None:
                wfs.append(w)
                period_df = df.loc[w.oos_position.index]
                luck[name] = luck_test(period_df, w.oos_position.shift(-1).fillna(0), n=200, fee=fee)

    if wfs:
        top = max(wfs, key=lambda w: w.oos_metrics["Sharpe"]).name
        best = next(r for r in results if r.name == top)
    else:
        cands = [r for r in results if r.name != "Buy & Hold" and r.metrics["Trades"] > 0]
        best = max(cands, key=lambda r: r.metrics["Sharpe"]) if cands else None
    from stock_analyzer.insider import insider_activity
    ins = insider_activity(ticker, 90, sec_contact, offline) if insider and not ticker.lower().endswith(".csv") else None
    label = os.path.splitext(os.path.basename(ticker))[0] if ticker.lower().endswith(".csv") else ticker.upper()
    return {"ticker": label, "source": source, "ind": ind, "snap": snapshot(ind),
            "results": results, "best": best, "wf": wfs, "luck": luck,
            "quality": quality_report(df, is_crypto(ticker)), "prices": df, "strategies": strategies, "insider": ins}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Educational market analysis, backtesting and walk-forward testing")
    p.add_argument("tickers", nargs="*")
    p.add_argument("--preset", choices=sorted(PRESETS), help="ready-made list: " + ", ".join(sorted(PRESETS)))
    p.add_argument("--period", default="5y", choices=["1y", "2y", "3y", "5y", "10y", "max"])
    p.add_argument("--capital", type=float, default=10_000)
    p.add_argument("--fee", type=float, default=0.001, help="cost per position change (0.001 = 0.1%%)")
    p.add_argument("--objective", default="Sharpe", choices=["Sharpe", "Calmar", "Total Return"],
                   help="what the optimiser maximises on training data")
    p.add_argument("--sizing", default="full", choices=["full", "vol"],
                   help="full = all-in when in a trade; vol = size by volatility (risk control)")
    p.add_argument("--target-vol", type=float, default=0.20, help="annual volatility target for --sizing vol")
    p.add_argument("--short", action="store_true", help="trend strategies go short instead of flat")
    p.add_argument("--no-ml", action="store_true", help="skip the AI model strategy (faster)")
    p.add_argument("--quick", action="store_true", help="skip walk-forward testing")
    p.add_argument("--no-insider", action="store_true", help="skip SEC insider-trading lookup (US stocks)")
    p.add_argument("--sec-contact", default=None, help="your e-mail for SEC's User-Agent rule (default: config.json)")
    p.add_argument("--offline", action="store_true", help="use cache or synthetic demo data only")
    p.add_argument("--no-open", action="store_true", help="don't open the report in a browser")
    a = p.parse_args(argv)
    if not a.sec_contact:
        try:
            import json as _json
            with open(os.path.join(HERE, "config.json")) as _f:
                a.sec_contact = _json.load(_f).get("sec_contact") or None
        except Exception:
            pass

    tickers = a.tickers or PRESETS[a.preset or "stocks"]
    if a.preset and a.tickers:
        tickers = a.tickers + [t for t in PRESETS[a.preset] if t not in a.tickers]

    items, t0 = [], time.time()
    for t in tickers:
        try:
            it = analyse(t, a.period, a.offline, a.capital, a.fee, not a.quick, a.objective,
                         a.sizing, a.short, a.target_vol, a.no_ml, not a.no_insider, a.sec_contact)
        except Exception as exc:
            print(f"[skip] {t}: {exc}")
            continue
        s, bh = it["snap"], it["results"][0].metrics
        print(f"\n=== {it['ticker']} ({it['source']}, {len(it['ind'])} bars) ===")
        if it.get("insider"):
            print(f"  [insiders 90d] {it['insider']['label']}")
        for issue in it["quality"]["issues"]:
            print(f"  [data check] {issue}")
        one_y = f"{s['perf_1y']*100:.1f}%" if s["perf_1y"] is not None else "-"
        print(f"Close {s['close']:,.2f} | bias {s['bias']} | 1Y {one_y}")
        print(f"Buy & Hold: return {bh['Total Return']*100:.1f}%, Sharpe {bh['Sharpe']:.2f}, max DD {bh['Max Drawdown']*100:.1f}%")
        for w in sorted(it["wf"], key=lambda w: w.oos_metrics["Sharpe"], reverse=True)[:3]:
            lp = it["luck"].get(w.name, {}).get("percentile")
            lp_txt = f", beats {lp*100:.0f}% of random" if lp == lp and lp is not None else ""
            print(f"  unseen-data  {w.name:22s} Sharpe {w.oos_metrics['Sharpe']:5.2f} (train {w.is_metrics['Sharpe']:.2f}), "
                  f"return {w.oos_metrics['Total Return']*100:6.1f}%, stable {w.stability*100:.0f}%{lp_txt}")
        items.append(it)

    if not items:
        print("No tickers could be analysed.")
        return 1
    portfolio = build_portfolio(items, a.capital) if len(items) > 1 else None
    if portfolio:
        pm, bm = portfolio["metrics"], portfolio["bh_metrics"]
        print(f"\n=== PORTFOLIO (unseen data, risk-balanced) === Sharpe {pm['Sharpe']:.2f}, return {pm['Total Return']*100:.1f}%, "
              f"max DD {pm['Max Drawdown']*100:.1f}%  |  equal-weight buy & hold: Sharpe {bm['Sharpe']:.2f}, max DD {bm['Max Drawdown']*100:.1f}%")
    settings = (f"period {a.period} | sizing {a.sizing}" + (f" (target vol {a.target_vol:.0%})" if a.sizing == "vol" else "")
                + f" | short {'on' if a.short else 'off'} | fee {a.fee:.2%} | optimise {a.objective}")
    plan = None
    if not a.quick:
        from stock_analyzer.runner import build_plan
        plan = build_plan(items, {})
        print("\nToday's plan (strict rule - only strategies that passed unseen-data tests):")
        for s in plan:
            print(f"  {s.ticker:10s} {s.action:10s} weight {s.target_weight:6.1%}  {s.reason}")
    path = build_report(items, os.path.join(HERE, "reports"), portfolio=portfolio, settings=settings, plan=plan)
    print(f"\nDone in {time.time()-t0:.0f}s. Report saved: {path}")
    if not a.no_open:
        webbrowser.open("file://" + path)
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Self-test: can the system fool itself?

Runs every strategy through walk-forward on many PURE RANDOM price series (no pattern to find).
An honest pipeline should show:
  * high Sharpe on TRAINING data (the optimiser always finds something that fit the past), but
  * Sharpe around 0 on UNSEEN data, roughly half the runs positive.
If unseen results were consistently positive on random data, the backtester would be leaking
future information. Run:  python3 validate.py
"""
import numpy as np
import pandas as pd

from stock_analyzer.data import synthetic_prices
from stock_analyzer.optimize import walk_forward
from stock_analyzer.strategies import STRATEGIES

N = 12
rows = []
for i in range(N):
    df = synthetic_prices(f"RW{i}", days=1500, seed=1000 + i, drift=0.0, vol=0.3)
    # pure random walk: remove the regime drift by rebuilding from shuffled returns
    rets = df["Close"].pct_change().dropna().sample(frac=1, random_state=i).to_numpy()
    close = 100 * np.cumprod(np.r_[1, 1 + rets])
    scale = close / df["Close"].to_numpy()
    df = df.mul(np.r_[scale], axis=0).assign(Volume=df["Volume"])
    for name, strat in STRATEGIES.items():
        w = walk_forward(df, strat, name, fee=0.001)
        if w:
            rows.append({"Strategy": name, "Train Sharpe": w.is_metrics["Sharpe"], "Unseen Sharpe": w.oos_metrics["Sharpe"]})
    print(f"series {i + 1}/{N} done", flush=True)

r = pd.DataFrame(rows)
summary = r.groupby("Strategy").agg(train=("Train Sharpe", "mean"), unseen=("Unseen Sharpe", "mean"),
                                    unseen_positive=("Unseen Sharpe", lambda s: (s > 0).mean()))
print("\nAverage over random series (there is NO real edge to find):")
print(summary.round(2).to_string())
overall_train, overall_unseen = r["Train Sharpe"].mean(), r["Unseen Sharpe"].mean()
print(f"\nOverall: train Sharpe {overall_train:.2f}  vs  unseen Sharpe {overall_unseen:.2f}")
ok = overall_unseen < 0.25
print("PASS - no hidden look-ahead; training results are optimistic, unseen results are honest."
      if ok else "WARNING - unseen results look too good on random data; check for leakage.")

"""Bar-by-bar Python replica of Ameen_Breakout_EA.mq5 (same rules, same order of events).
Returns per-bar account returns (fraction of equity), so any window can be scored on its own."""
from __future__ import annotations
import numpy as np, pandas as pd

def load(name, interval="1d", h4=False):
    df = pd.read_csv(f"data/{name}_{interval}.csv", index_col=0)
    df.index = pd.to_datetime(df.index, utc=True).tz_convert(None)
    df = df[["Open", "High", "Low", "Close"]].astype(float).dropna()
    df = df[(df["High"] >= df["Low"]) & (df["Close"] > 0)]
    if h4:
        df = df.resample("4h", label="left", closed="left").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
    # drop flat placeholder bars (High==Low==Open==Close with no move) that futures feeds sometimes contain
    flat = (df["High"] == df["Low"])
    return df[~flat]

def ema(s, n): return s.ewm(span=n, adjust=False, min_periods=n).mean()
def atr(df, n):
    pc = df["Close"].shift(1)
    tr = pd.concat([df["High"]-df["Low"], (df["High"]-pc).abs(), (df["Low"]-pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1/n, adjust=False, min_periods=n).mean()   # Wilder-style, close to MT5 iATR

def simulate(df, mode="either", k_ema=20, k_mult=2.0, k_atr=10, d_in=20, d_out=10, long_ok=True, short_ok=True,
             trend=True, trend_n=200, atr_n=14, stop=2.5, trail=3.0, risk=0.01, spread=0.0):
    o, h, l, c = (df[x].to_numpy() for x in ("Open", "High", "Low", "Close"))
    km = ema(df["Close"], k_ema).to_numpy(); ka = atr(df, k_atr).to_numpy()
    a = atr(df, atr_n).to_numpy(); tr = ema(df["Close"], trend_n).to_numpy()
    hh_in = df["High"].rolling(d_in).max().to_numpy(); ll_in = df["Low"].rolling(d_in).min().to_numpy()
    hh_out = df["High"].rolling(d_out).max().to_numpy(); ll_out = df["Low"].rolling(d_out).min().to_numpy()
    n = len(df); ret = np.zeros(n); trades = []
    pos = 0; entry = sl = units = mark = 0.0; ent_i = 0; peak = trough = 0.0
    eq = 1.0
    start = max(trend_n, d_in, k_ema, atr_n) + 3

    def close_at(px):
        nonlocal pos
        p = pos * units * (px - mark)
        trades.append(pos * (px - entry) / entry)
        pos = 0
        return p

    for i in range(start, n):
        j = i - 1                                    # last CLOSED bar (EA uses shift 1)
        cl = c[j]
        if np.isnan(km[j]) or np.isnan(a[j]) or np.isnan(tr[j]) or np.isnan(hh_in[j-1]) or np.isnan(hh_out[j-1]):
            continue
        ku, kl = km[j] + k_mult*ka[j], km[j] - k_mult*ka[j]
        du, dl = hh_in[j-1], ll_in[j-1]              # Donchian of the bars BEFORE the signal bar
        xu, xl = hh_out[j-1], ll_out[j-1]
        kL, kS, dL, dS = cl > ku, cl < kl, cl > du, cl < dl
        if mode == "keltner": le, se = kL, kS
        elif mode == "donchian": le, se = dL, dS
        else: le, se = (kL or dL), (kS or dS)
        if trend: le, se = (le and cl > tr[j]), (se and cl < tr[j])
        le, se = (le and long_ok), (se and short_ok)
        lx = (cl < km[j]) if mode == "keltner" else (cl < xl) if mode == "donchian" else (cl < km[j] or cl < xl)
        sx = (cl > km[j]) if mode == "keltner" else (cl > xu) if mode == "donchian" else (cl > km[j] or cl > xu)
        pnl = 0.0
        # 1) exit on signal at this bar's open, otherwise move the trailing stop
        if pos != 0 and ((pos > 0 and (lx or se)) or (pos < 0 and (sx or le))):
            pnl += close_at(o[i] - pos*spread/2)
        elif pos != 0 and trail > 0 and j > ent_i:
            if pos > 0:
                peak = max(peak, h[j]); sl = max(sl, peak - trail*a[j])
            else:
                trough = min(trough, l[j]); sl = min(sl, trough + trail*a[j])
        # 2) new entry at this bar's open
        if pos == 0 and (le or se):
            dist = stop*a[j]
            d = 1 if le else -1
            entry = o[i] + d*spread/2
            mark = entry
            sl = entry - d*dist
            units = (eq*risk)/dist
            pos, ent_i, peak, trough = d, i, entry, entry
        # 3) stop loss during this bar (gap through the stop fills at the open)
        if pos > 0 and l[i] <= sl:
            pnl += close_at((o[i] if o[i] < sl else sl) - spread/2)
        elif pos < 0 and h[i] >= sl:
            pnl += close_at((o[i] if o[i] > sl else sl) + spread/2)
        # 4) mark to market at the close
        if pos != 0:
            pnl += pos*units*(c[i] - mark); mark = c[i]
        ret[i] = pnl/eq
        eq += pnl
    return pd.Series(ret, index=df.index), trades


def stats(r, trades, bars_per_year):
    eq = (1 + r).cumprod()
    yrs = len(r)/bars_per_year
    mdd = float((eq/eq.cummax() - 1).min())
    sd = r.std()
    t = np.array(trades) if trades else np.array([0.0])
    wins, losses = t[t > 0].sum(), -t[t < 0].sum()
    return {"final": float(eq.iloc[-1]), "cagr": float(eq.iloc[-1]**(1/yrs) - 1) if eq.iloc[-1] > 0 else -1,
            "sharpe": float(r.mean()/sd*np.sqrt(bars_per_year)) if sd > 0 else 0.0, "mdd": mdd,
            "trades": len(trades), "win": float((t > 0).mean()) if trades else 0.0,
            "pf": float(wins/losses) if losses > 0 else 0.0}

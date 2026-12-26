import sys, pickle, collections, numpy as np, pandas as pd
sys.path.insert(0, '.')
from ea_sim import stats
f, train, test, min_tr = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
D = pickle.load(open(f, "rb")); res, bpy, close = D["res"], D["bpy"], D["close"]
n = len(close); start = 260
def sharpe(r): sd = r.std(); return r.mean()/sd*np.sqrt(bpy) if sd > 0 else 0
def ntr(r): return int(((r != 0) & (r.shift(1).fillna(0) == 0)).sum())   # rough count of trade starts
oos, rows, picks = [], [], []
t0 = start
while t0 + train < n:
    tr_sl, te_sl = slice(t0, t0+train), slice(t0+train, min(t0+train+test, n))
    best, bs = None, -9
    for c, r, _ in res:
        rr = r.iloc[tr_sl]
        if ntr(rr) < min_tr: continue
        s = sharpe(rr)
        if s > bs: bs, best = s, (c, r)
    c, r = best
    o = r.iloc[te_sl]; oos.append(o); picks.append(c)
    m = close.iloc[te_sl]
    rows.append((str(o.index[0].date()), str(o.index[-1].date()), round(bs, 2), round(sharpe(o), 2),
                 round(float((1+o).prod()-1)*100, 1), round(float(m.iloc[-1]/m.iloc[0]-1)*100, 1),
                 f"{c['mode']} km{c['k_mult']} d{c['d_in']}/{c['d_out']} tr{int(c['trend'])} sh{int(c['short_ok'])} st{c['stop']} tl{c['trail']}"))
    t0 += test
O = pd.concat(oos)
s = stats(O, [], bpy)
bh = close.pct_change().reindex(O.index).fillna(0); sb = stats(bh, [], bpy)
print(f"OOS {O.index[0].date()} -> {O.index[-1].date()}  windows {len(rows)}")
print(f"  EA (1% risk):  final x{s['final']:.2f}  CAGR {s['cagr']*100:5.1f}%  Sharpe {s['sharpe']:.2f}  maxDD {s['mdd']*100:5.1f}%")
print(f"  Buy & hold  :  final x{sb['final']:.2f}  CAGR {sb['cagr']*100:5.1f}%  Sharpe {sb['sharpe']:.2f}  maxDD {sb['mdd']*100:5.1f}%")
print(f"  stability (OOS windows with Sharpe>0): {np.mean([r[3] > 0 for r in rows])*100:.0f}%")
print("  test window      IS_Sh OOS_Sh OOS% Mkt%  params")
for r in rows: print("  ", *r)
cnt = collections.Counter((p['mode'], p['trend'], p['short_ok']) for p in picks)
print("  most picked (mode, trend, short):", cnt.most_common(3))
# latest settings (what the live EA would use today)
t_last = slice(max(start, n-train), n); best, bs = None, -9
for c, r, _ in res:
    rr = r.iloc[t_last]
    if ntr(rr) < min_tr: continue
    if sharpe(rr) > bs: bs, best = sharpe(rr), c
print("  LATEST:", best, "train Sharpe", round(bs, 2))

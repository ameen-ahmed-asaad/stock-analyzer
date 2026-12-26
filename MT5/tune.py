import sys, itertools, pickle, time, numpy as np, pandas as pd
sys.path.insert(0, '.')
from ea_sim import load, simulate, stats
name, interval, h4 = sys.argv[1], sys.argv[2], sys.argv[3] == "h4"
df = load(name, interval, h4=h4)
bpy = 252 if not h4 else 252*6
spread = {"gold": 0.35, "dow_fut": 3.0}[name]
grid = dict(mode=["keltner", "donchian", "either"], k_mult=[1.5, 2.0, 2.5], d_in=[20, 55], d_out=[10, 20],
            trend=[True, False], short_ok=[True, False], stop=[2.0, 3.0], trail=[0.0, 3.0, 5.0])
keys = list(grid)
combos = [dict(zip(keys, v)) for v in itertools.product(*grid.values())]
# drop duplicates: keltner mode ignores donchian params
seen, uniq = set(), []
for c in combos:
    k = tuple((kk, vv) for kk, vv in c.items() if not (c["mode"] == "keltner" and kk in ("d_in", "d_out")) and not (c["mode"] == "donchian" and kk == "k_mult"))
    if k not in seen: seen.add(k); uniq.append(c)
t0 = time.time(); res = []
for c in uniq:
    r, tr = simulate(df, spread=spread, **c)
    res.append((c, r, tr))
pickle.dump({"df_index": df.index, "close": df["Close"], "res": res, "bpy": bpy}, open(f"tune_{name}_{interval}{'_h4' if h4 else ''}.pkl", "wb"))
print(name, interval, "h4" if h4 else "", len(uniq), "combos", round(time.time()-t0), "s")

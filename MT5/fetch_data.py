"""Downloads Gold and Dow Jones history so Claude can tune the EA in Python before MetaTrader."""
import os, warnings
warnings.filterwarnings("ignore")
import yfinance as yf
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(out, exist_ok=True)
jobs = [("GC=F", "gold"), ("XAUUSD=X", "xauusd_spot"), ("^DJI", "dow"), ("YM=F", "dow_fut")]
for sym, name in jobs:
    for interval, period in (("1d", "max"), ("1h", "730d")):
        try:
            df = yf.download(sym, period=period, interval=interval, auto_adjust=False, progress=False, threads=False)
            if df is None or df.empty:
                print(f"{name} {interval}: no data"); continue
            if hasattr(df.columns, "levels"):
                df.columns = df.columns.get_level_values(0)
            path = os.path.join(out, f"{name}_{interval}.csv")
            df.to_csv(path)
            print(f"{name} {interval}: {len(df)} rows  {df.index[0]} -> {df.index[-1]}")
        except Exception as e:
            print(f"{name} {interval}: failed {e}")
print("DONE - tell Claude 'خلص'")

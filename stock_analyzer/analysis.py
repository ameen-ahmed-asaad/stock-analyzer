"""Plain-language snapshot of where an asset stands today (educational, not advice)."""
from __future__ import annotations

import pandas as pd

from .data import periods_per_year


def snapshot(ind: pd.DataFrame) -> dict:
    last = ind.iloc[-1]
    c = float(last["Close"])
    notes, score = [], 0

    def has(*cols):
        return all(col in ind and pd.notna(last[col]) for col in cols)

    if has("SMA200"):
        up = c > last["SMA200"]
        notes.append(f"Price is {'above' if up else 'below'} the 200-day average "
                     f"({'long-term uptrend' if up else 'long-term downtrend'}).")
        score += 1 if up else -1
    if has("SMA50", "SMA200"):
        gc = last["SMA50"] > last["SMA200"]
        notes.append(f"50-day average is {'above' if gc else 'below'} the 200-day "
                     f"({'golden-cross' if gc else 'death-cross'} regime).")
        score += 1 if gc else -1
    if has("RSI14"):
        r = float(last["RSI14"])
        if r >= 70:
            notes.append(f"RSI {r:.0f}: overbought - momentum is stretched."); score -= 1
        elif r <= 30:
            notes.append(f"RSI {r:.0f}: oversold - selling may be stretched."); score += 1
        else:
            notes.append(f"RSI {r:.0f}: neutral range.")
    if has("MACD", "MACD_Signal"):
        pos = last["MACD"] > last["MACD_Signal"]
        notes.append(f"MACD is {'above' if pos else 'below'} its signal line "
                     f"({'positive' if pos else 'negative'} momentum).")
        score += 1 if pos else -1
    if has("ADX", "PLUS_DI", "MINUS_DI"):
        a = float(last["ADX"])
        strength = "strong" if a >= 25 else "weak / no"
        side = "up" if last["PLUS_DI"] > last["MINUS_DI"] else "down"
        notes.append(f"ADX {a:.0f}: {strength} trend, direction {side}.")
        if a >= 25:
            score += 1 if side == "up" else -1
    if has("DC_Upper", "DC_Lower"):
        if c > last["DC_Upper"]:
            notes.append("Closed above the 20-day Donchian channel (fresh breakout)."); score += 1
        elif c < last["DC_Lower"]:
            notes.append("Closed below the 20-day Donchian channel (breakdown)."); score -= 1
    if has("KC_Upper", "KC_Lower"):
        if c > last["KC_Upper"]:
            notes.append("Price is above the Keltner channel (strong push, often extended).")
        elif c < last["KC_Lower"]:
            notes.append("Price is below the Keltner channel.")
    if has("BB_Upper", "BB_Lower"):
        if c > last["BB_Upper"]:
            notes.append("Price closed above the upper Bollinger Band.")
        elif c < last["BB_Lower"]:
            notes.append("Price closed below the lower Bollinger Band.")
    if has("STOCH_K"):
        k = float(last["STOCH_K"])
        if k >= 80:
            notes.append(f"Stochastic {k:.0f}: near the top of its recent range.")
        elif k <= 20:
            notes.append(f"Stochastic {k:.0f}: near the bottom of its recent range.")

    bias = "Bullish" if score >= 3 else "Bearish" if score <= -3 else "Neutral"
    ppy = periods_per_year(ind)
    ret = ind["Close"].pct_change()
    month, quarter = round(ppy / 12), round(ppy / 4)

    def perf(n):
        return float(ind["Close"].iloc[-1] / ind["Close"].iloc[-n - 1] - 1) if len(ind) > n else None

    return {
        "date": ind.index[-1].strftime("%Y-%m-%d"), "close": c, "bias": bias, "score": score,
        "notes": notes, "perf_1m": perf(month), "perf_3m": perf(quarter), "perf_1y": perf(ppy),
        "volatility": float(ret.tail(60).std() * ppy ** 0.5),
        "atr": float(last["ATR14"]) if has("ATR14") else None,
    }

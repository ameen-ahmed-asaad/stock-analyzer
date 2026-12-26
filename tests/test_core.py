import numpy as np
import pandas as pd
import pytest

from stock_analyzer.backtest import buy_and_hold, run_backtest
from stock_analyzer.data import synthetic_prices
from stock_analyzer.indicators import add_all, atr, bollinger, ema, macd, rsi, sma
from stock_analyzer.strategies import STRATEGIES


@pytest.fixture
def df():
    return synthetic_prices("TEST", days=600, seed=42)


def test_sma_simple():
    s = pd.Series([1, 2, 3, 4, 5], dtype=float)
    assert sma(s, 3).tolist()[2:] == [2.0, 3.0, 4.0]
    assert sma(s, 3).isna().sum() == 2


def test_ema_matches_pandas():
    s = pd.Series(np.arange(1, 51), dtype=float)
    assert np.allclose(ema(s, 10).dropna(), s.ewm(span=10, adjust=False).mean()[9:])


def test_rsi_bounds_and_extremes():
    up = pd.Series(np.arange(1, 60), dtype=float)
    assert rsi(up).dropna().eq(100).all()
    down = pd.Series(np.arange(60, 1, -1), dtype=float)
    assert rsi(down).dropna().lt(1e-9).all()
    noisy = synthetic_prices("X", 300, seed=1)["Close"]
    r = rsi(noisy).dropna()
    assert ((r >= 0) & (r <= 100)).all()


def test_macd_hist_is_difference(df):
    m = macd(df["Close"]).dropna()
    assert np.allclose(m["MACD_Hist"], m["MACD"] - m["MACD_Signal"])


def test_bollinger_order(df):
    b = bollinger(df["Close"]).dropna()
    assert (b["BB_Upper"] >= b["BB_Mid"]).all() and (b["BB_Mid"] >= b["BB_Lower"]).all()


def test_atr_positive(df):
    assert (atr(df).dropna() > 0).all()


def test_add_all_columns(df):
    out = add_all(df)
    for c in ["SMA50", "SMA200", "RSI14", "MACD", "BB_Upper", "ATR14", "Volatility20"]:
        assert c in out


def test_buy_and_hold_equals_price_change(df):
    r = buy_and_hold(df, 10_000)
    expected = df["Close"].iloc[-1] / df["Close"].iloc[0]
    assert r.equity.iloc[-1] == pytest.approx(10_000 * expected, rel=1e-9)


def test_flat_position_keeps_capital(df):
    r = run_backtest(df, pd.Series(0.0, index=df.index), "flat")
    assert r.equity.iloc[-1] == pytest.approx(10_000)
    assert r.metrics["Trades"] == 0


def test_no_lookahead():
    # Price jumps +50% on day 3. A signal created on day 3's close must NOT earn that jump.
    idx = pd.bdate_range("2024-01-01", periods=6)
    close = pd.Series([100, 100, 100, 150, 150, 150], index=idx, dtype=float)
    df = pd.DataFrame({"Open": close, "High": close, "Low": close, "Close": close, "Volume": 1}, index=idx)
    pos = pd.Series([0, 0, 0, 1, 1, 1], index=idx, dtype=float)
    r = run_backtest(df, pos, fee=0.0)
    assert r.equity.iloc[-1] == pytest.approx(10_000)
    pos_early = pd.Series([0, 0, 1, 1, 1, 1], index=idx, dtype=float)
    assert run_backtest(df, pos_early, fee=0.0).equity.iloc[-1] == pytest.approx(15_000)


def test_fees_reduce_equity(df):
    pos = STRATEGIES["MACD Trend"](df)
    no_fee = run_backtest(df, pos, fee=0.0).equity.iloc[-1]
    with_fee = run_backtest(df, pos, fee=0.01).equity.iloc[-1]
    assert with_fee < no_fee


@pytest.mark.parametrize("name", list(STRATEGIES))
def test_strategies_valid_positions_default(df, name):
    pos = STRATEGIES[name](df)
    assert len(pos) == len(df)
    assert set(pos.unique()) <= {0.0, 1.0}
    r = run_backtest(df, pos, name)
    assert np.isfinite(list(r.metrics.values())).all()

import numpy as np
import pandas as pd
import pytest

import main
from stock_analyzer.backtest import run_backtest
from stock_analyzer.data import synthetic_prices
from stock_analyzer.ml import features, fit_logistic, ml_signal
from stock_analyzer.portfolio import build_portfolio, risk_parity
from stock_analyzer.risk import long_short, vol_target, wrap
from stock_analyzer.sources import binance_symbol, quality_report, stooq_symbol
from stock_analyzer.strategies import STRATEGIES


@pytest.fixture(scope="module")
def stock():
    return synthetic_prices("V3S", days=1300, seed=11)


# ---------------------------------------------------------------- sources & quality
def test_symbol_mapping():
    assert binance_symbol("BTC-USD") == "BTCUSDT"
    assert binance_symbol("ETH-USDT") == "ETHUSDT"
    assert binance_symbol("AAPL") is None
    assert stooq_symbol("AAPL") == "aapl.us"
    assert stooq_symbol("BRK-B") == "brk.b.us"
    assert stooq_symbol("2222.SR") is None and stooq_symbol("^GSPC") is None


def test_quality_clean_and_dirty(stock):
    assert quality_report(stock, False)["ok"]
    bad = stock.copy()
    bad.iloc[500, 3] *= 2.5                     # spike
    bad = bad.drop(bad.index[700:720])           # gap
    q = quality_report(bad, False)
    assert not q["ok"] and len(q["issues"]) >= 2


# ---------------------------------------------------------------- backtest with short / fractional
def test_short_profits_when_price_falls():
    idx = pd.bdate_range("2024-01-01", periods=5)
    c = pd.Series([100, 90, 80, 70, 60], index=idx, dtype=float)
    df = pd.DataFrame({"Open": c, "High": c, "Low": c, "Close": c, "Volume": 1})
    r = run_backtest(df, pd.Series(-1.0, index=idx), fee=0.0)
    assert r.equity.iloc[-1] > 10_000
    assert r.trades.iloc[0]["Side"] == "Short" and r.trades.iloc[0]["Return"] > 0


def test_half_position_half_return():
    idx = pd.bdate_range("2024-01-01", periods=3)
    c = pd.Series([100, 110, 121], index=idx, dtype=float)
    df = pd.DataFrame({"Open": c, "High": c, "Low": c, "Close": c, "Volume": 1})
    r = run_backtest(df, pd.Series(0.5, index=idx), fee=0.0)
    assert r.equity.iloc[-1] == pytest.approx(10_000 * 1.05 * 1.05)


def test_trades_split_on_direction_change():
    idx = pd.bdate_range("2024-01-01", periods=8)
    c = pd.Series(np.arange(100, 108), index=idx, dtype=float)
    df = pd.DataFrame({"Open": c, "High": c, "Low": c, "Close": c, "Volume": 1})
    pos = pd.Series([1, 1, 1, -1, -1, 0, 1, 1], index=idx, dtype=float)
    t = run_backtest(df, pos, fee=0.0).trades
    assert list(t["Side"]) == ["Long", "Short", "Long"]


# ---------------------------------------------------------------- risk transforms
def test_vol_target_caps_and_scales(stock):
    base = pd.Series(1.0, index=stock.index)
    sized = vol_target(stock, base, target=0.10)
    assert sized.max() <= 1.0 and sized.min() >= 0
    assert sized.iloc[30:].mean() < 0.9                 # 25% vol asset at 10% target -> partial size
    r_full = run_backtest(stock, base).metrics["Volatility"]
    r_vt = run_backtest(stock, sized).metrics["Volatility"]
    assert r_vt < r_full * 0.7


def test_vol_target_is_causal(stock):
    base = pd.Series(1.0, index=stock.index)
    a = vol_target(stock, base)
    alt = stock.copy(); alt.iloc[900:, :4] *= np.linspace(1, 3, len(alt) - 900)[:, None]
    b = vol_target(alt, base)
    pd.testing.assert_series_equal(a.iloc[:900], b.iloc[:900])


def test_long_short_mapping():
    assert long_short(pd.Series([0.0, 1.0])).tolist() == [-1.0, 1.0]


def test_wrap_short_only_for_trend_and_no_warmup_short(stock):
    trend = wrap(STRATEGIES["SMA Crossover"], "full", True)(stock)
    assert (trend < 0).any()
    assert (trend.iloc[:230] >= 0).all()
    rev = wrap(STRATEGIES["RSI Mean Reversion"], "full", True)(stock)
    assert (rev >= 0).all()


def test_wrap_keeps_grid():
    w = wrap(STRATEGIES["Donchian Breakout"], "vol", True)
    assert w.grid == STRATEGIES["Donchian Breakout"].grid


# ---------------------------------------------------------------- ML
def test_features_causal(stock):
    a = features(stock)
    alt = stock.copy(); alt.iloc[1000:, :4] *= 2
    b = features(alt)
    pd.testing.assert_frame_equal(a.iloc[:1000], b.iloc[:1000])


def test_logistic_learns_simple_rule():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2000, 2))
    y = (x[:, 0] > 0).astype(float)
    w = fit_logistic(np.c_[np.ones(2000), x], y, l2=0.1, iters=500, lr=0.5)
    assert w[1] > 1 and abs(w[2]) < 0.5


def test_ml_no_lookahead(stock):
    pos_a, prob_a = ml_signal(stock, horizon=5)
    alt = stock.copy(); alt.iloc[1000:, :4] *= 3
    pos_b, prob_b = ml_signal(alt, horizon=5)
    np.testing.assert_allclose(prob_a.iloc[:1000].to_numpy(), prob_b.iloc[:1000].to_numpy(), equal_nan=True)


def test_ml_finds_real_pattern():
    """Plant a genuine, learnable pattern: after 3 down days the next day tends to rise."""
    rng = np.random.default_rng(5)
    n = 2000
    r = rng.normal(0, 0.01, n)
    for i in range(3, n):
        if r[i - 1] < 0 and r[i - 2] < 0 and r[i - 3] < 0:
            r[i] = abs(r[i]) + 0.004
    c = 100 * np.cumprod(1 + r)
    idx = pd.bdate_range("2015-01-01", periods=n)
    df = pd.DataFrame({"Open": c, "High": c * 1.005, "Low": c * 0.995, "Close": c, "Volume": 1.0}, index=idx)
    pos, prob = ml_signal(df, horizon=1, threshold=0.5)
    res = run_backtest(df.iloc[600:], pos.iloc[600:], fee=0.0)
    assert res.metrics["Sharpe"] > 0.5


# ---------------------------------------------------------------- portfolio
def test_risk_parity_weights_sum_to_one():
    rng = np.random.default_rng(1)
    R = pd.DataFrame({"a": rng.normal(0, 0.01, 300), "b": rng.normal(0, 0.03, 300)},
                     index=pd.bdate_range("2022-01-03", periods=300))
    W = risk_parity(R)
    assert np.allclose(W.sum(axis=1), 1)
    assert W["a"].iloc[100:].mean() > W["b"].iloc[100:].mean()   # calmer asset gets more weight


def test_portfolio_end_to_end():
    items = [main.analyse(t, "5y", True, 10_000, 0.001, skip_ml=True) for t in ["PA", "PB-USD"]]
    pf = build_portfolio(items)
    assert pf is not None
    assert pf["corr"].shape == (2, 2)
    assert np.isfinite(list(pf["metrics"].values())).all()
    assert abs(pf["avg_weights"].sum() - 1) < 1e-6


def test_cli_runs_all_modes(tmp_path):
    for extra in ([], ["--sizing", "vol"], ["--short"], ["--quick"]):
        assert main.main(["ZA", "ZB-USD", "--offline", "--no-open", "--period", "3y", "--no-ml"] + extra) == 0

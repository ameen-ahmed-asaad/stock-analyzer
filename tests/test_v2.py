import numpy as np
import pandas as pd
import pytest

from stock_analyzer.analysis import snapshot
from stock_analyzer.backtest import compute_metrics, run_backtest
from stock_analyzer.data import _clean, is_crypto, load_prices, periods_per_year, synthetic_prices
from stock_analyzer.indicators import add_all, adx, cci, donchian, keltner, obv, stochastic, williams_r
from stock_analyzer.optimize import grid_search, luck_test, param_combos, walk_forward
from stock_analyzer.strategies import STRATEGIES, apply_atr_stop, hold_state


@pytest.fixture(scope="module")
def stock():
    return synthetic_prices("STK", days=1300, seed=3)


@pytest.fixture(scope="module")
def coin():
    return synthetic_prices("COIN-USD", days=1500, seed=9)


# ------------------------------------------------------------ data / crypto
def test_crypto_detection():
    assert is_crypto("BTC-USD") and is_crypto("eth-usdt")
    assert not is_crypto("AAPL") and not is_crypto("2222.SR")


def test_periods_per_year(stock, coin):
    assert periods_per_year(stock) == 252
    assert periods_per_year(coin) == 365


def test_crypto_calendar_has_weekends(coin):
    assert (coin.index.dayofweek >= 5).any()


def test_synthetic_valid_ohlc(stock, coin):
    for d in (stock, coin):
        assert (d["High"] >= d[["Open", "Close"]].max(axis=1) - 1e-9).all()
        assert (d["Low"] <= d[["Open", "Close"]].min(axis=1) + 1e-9).all()
        assert (d["Close"] > 0).all()


def test_synthetic_deterministic():
    a = synthetic_prices("AAA", 300)
    b = synthetic_prices("AAA", 300)
    pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True))


def test_offline_period_lengths():
    d1, _ = load_prices("ZZZ", "1y", offline=True, use_cache=False)
    d5, _ = load_prices("ZZZ", "5y", offline=True, use_cache=False)
    c1, _ = load_prices("ZZZ-USD", "1y", offline=True, use_cache=False)
    assert len(d1) == 252 and len(d5) == 1260 and len(c1) == 365


def test_clean_handles_multiindex_tz_and_gaps():
    d = synthetic_prices("Q", 80)
    mi = d.copy()
    mi.columns = pd.MultiIndex.from_product([d.columns, ["Q"]])
    mi.index = mi.index.tz_localize("America/New_York")
    mi.iloc[3, 0] = np.nan
    mi = pd.concat([mi, mi.iloc[[-1]]])  # duplicate row
    out = _clean(mi)
    assert list(out.columns) == ["Open", "High", "Low", "Close", "Volume"]
    assert out.index.tz is None and out.index.is_unique and out.isna().sum().sum() == 0


def test_annualisation_uses_ppy():
    r = pd.Series([0.01, -0.005] * 100)
    eq = (1 + r).cumprod()
    a = compute_metrics(r, eq, ppy=252)["Volatility"]
    b = compute_metrics(r, eq, ppy=365)["Volatility"]
    assert b / a == pytest.approx(np.sqrt(365 / 252))


# ------------------------------------------------------------ indicators
def test_donchian_uses_previous_bars(stock):
    dc = donchian(stock, 20).dropna()
    hh = stock["High"].rolling(20).max().shift(1).dropna()
    assert np.allclose(dc["DC_Upper"], hh.loc[dc.index])
    # a breakout is possible because today's high is excluded
    assert (stock["Close"].loc[dc.index] > dc["DC_Upper"]).any()


def test_keltner_order(stock):
    k = keltner(stock).dropna()
    assert (k["KC_Upper"] > k["KC_Mid"]).all() and (k["KC_Mid"] > k["KC_Lower"]).all()


def test_oscillator_ranges(stock):
    st = stochastic(stock).dropna()
    assert st["STOCH_K"].between(0, 100).all()
    w = williams_r(stock).dropna()
    assert w.between(-100, 0).all()
    a = adx(stock).dropna()
    assert a["ADX"].between(0, 100).all()
    assert np.isfinite(cci(stock).dropna()).all()


def test_adx_strong_uptrend():
    idx = pd.bdate_range("2020-01-01", periods=200)
    c = pd.Series(np.linspace(100, 300, 200), index=idx)
    df = pd.DataFrame({"Open": c, "High": c + 1, "Low": c - 1, "Close": c, "Volume": 1})
    a = adx(df).iloc[-1]
    assert a["ADX"] > 40 and a["PLUS_DI"] > a["MINUS_DI"]


def test_obv_direction():
    idx = pd.bdate_range("2020-01-01", periods=4)
    df = pd.DataFrame({"Close": [1, 2, 1, 3], "Volume": [10, 10, 5, 7]}, index=idx, dtype=float)
    assert obv(df).tolist() == [0, 10, 5, 12]


def test_add_all_no_inf(stock):
    out = add_all(stock).replace([np.inf, -np.inf], np.nan)
    assert out.iloc[250:].drop(columns=["Return"]).notna().all().all()


# ------------------------------------------------------------ strategies
def test_hold_state():
    idx = range(6)
    e = pd.Series([0, 1, 0, 0, 0, 1], index=idx).astype(bool)
    x = pd.Series([0, 0, 0, 1, 0, 0], index=idx).astype(bool)
    assert hold_state(e, x).tolist() == [0, 1, 1, 0, 0, 1]


def test_atr_stop_exits_on_crash_and_waits():
    idx = pd.bdate_range("2021-01-01", periods=60)
    c = np.r_[np.linspace(100, 120, 40), np.full(5, 80.0), np.linspace(81, 90, 15)]
    c = pd.Series(c, index=idx)
    df = pd.DataFrame({"Open": c, "High": c + 0.5, "Low": c - 0.5, "Close": c, "Volume": 1})
    base = pd.Series(1.0, index=idx)
    out = apply_atr_stop(df, base, mult=3)
    assert out.iloc[:40].sum() > 20       # held during the uptrend
    assert out.iloc[40:].sum() == 0       # stopped on the crash and stays out (no new signal)
    base2 = base.copy(); base2.iloc[50] = 0  # signal resets -> may re-enter
    assert apply_atr_stop(df, base2, mult=3).iloc[51:].sum() > 0


def test_stop_never_adds_exposure(stock):
    for name in ["SMA Crossover", "Donchian Breakout", "ADX Trend"]:
        base = STRATEGIES[name](stock, stop=0)
        stopped = STRATEGIES[name](stock, stop=2)
        assert (stopped <= base).all()


@pytest.mark.parametrize("name", list(STRATEGIES))
def test_every_grid_combo_runs(stock, name):
    strat = STRATEGIES[name]
    for params in param_combos(strat.grid):
        pos = strat(stock, **params)
        assert len(pos) == len(stock)
        assert set(np.unique(pos)) <= {0.0, 1.0}


@pytest.mark.parametrize("name", list(STRATEGIES))
def test_strategy_is_causal(stock, name):
    """Changing FUTURE prices must not change PAST decisions."""
    strat = STRATEGIES[name]
    base = strat(stock)
    cut = 900
    altered = stock.copy()
    altered.iloc[cut:, :4] *= 1.7
    after = strat(altered)
    pd.testing.assert_series_equal(base.iloc[:cut], after.iloc[:cut], check_names=False)


# ------------------------------------------------------------ optimiser / walk-forward
def test_param_combos():
    assert len(param_combos({"a": [1, 2], "b": [3, 4, 5]})) == 6
    assert param_combos({}) == [{}]


def test_grid_search_sorted(stock):
    r = grid_search(stock, STRATEGIES["EMA Crossover"])
    assert len(r) == len(param_combos(STRATEGIES["EMA Crossover"].grid))
    assert r["_score"].is_monotonic_decreasing


def test_walk_forward_windows_do_not_overlap(stock):
    w = walk_forward(stock, STRATEGIES["Donchian Breakout"], "D")
    assert w is not None and len(w.windows) >= 3
    for _, row in w.windows.iterrows():
        assert row["Train to"] < row["Test from"]
    assert w.oos_returns.index.is_unique
    assert w.oos_returns.index.min() > stock.index[200 + 2 * 252 - 1]


def test_walk_forward_no_future_leak(stock):
    """Altering prices after a test window must not change that window's chosen params or result."""
    strat = STRATEGIES["SMA Crossover"]
    w1 = walk_forward(stock, strat, "S")
    first_test_end = pd.Timestamp(w1.windows.iloc[0]["Test to"])
    altered = stock.copy()
    altered.loc[altered.index > first_test_end, ["Open", "High", "Low", "Close"]] *= 0.5
    w2 = walk_forward(altered, strat, "S")
    assert w1.windows.iloc[0]["Params"] == w2.windows.iloc[0]["Params"]
    assert w1.windows.iloc[0]["OOS Return"] == pytest.approx(w2.windows.iloc[0]["OOS Return"])


def test_walk_forward_too_short():
    assert walk_forward(synthetic_prices("S", 300), STRATEGIES["MACD Trend"]) is None


def test_luck_test_perfect_foresight_scores_high(stock):
    future_up = (stock["Close"].shift(-1) > stock["Close"]).astype(float)  # cheating signal
    res = luck_test(stock, future_up, n=100, fee=0.0)
    assert res["percentile"] > 0.95


def test_luck_test_random_is_not_special(stock):
    """Random signals should land anywhere (uniform) - on average near the middle."""
    pcts = []
    for seed in range(12):
        rng = np.random.default_rng(seed)
        rnd = pd.Series((rng.random(len(stock)) > 0.5).astype(float), index=stock.index)
        pcts.append(luck_test(stock, rnd, n=100, fee=0.0, seed=seed + 100)["percentile"])
    assert 0.25 < np.mean(pcts) < 0.75


# ------------------------------------------------------------ analysis
def test_snapshot_fields(coin):
    s = snapshot(add_all(coin))
    assert s["bias"] in {"Bullish", "Bearish", "Neutral"}
    assert s["notes"] and s["perf_1y"] is not None and s["volatility"] > 0

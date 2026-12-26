import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import trade
from stock_analyzer.brokers.paper import PaperBroker
from stock_analyzer.data import synthetic_prices
from stock_analyzer.runner import rebalance
from stock_analyzer.signals import DEFAULT_RULES, Signal, allocate, asset_signal, qualifies
from stock_analyzer.strategies import Strategy


def fake_wf(name, sharpe=1.0, stab=0.8, trades=10, params=None):
    return SimpleNamespace(name=name, oos_metrics={"Sharpe": sharpe}, stability=stab, oos_trades=trades,
                           last_params=params or {})


# ---------------------------------------------------------------- qualification
@pytest.mark.parametrize("kw,luck,ok", [
    ({}, 0.9, True),
    ({"sharpe": 0.1}, 0.9, False),
    ({"stab": 0.3}, 0.9, False),
    ({"trades": 1}, 0.9, False),
    ({}, 0.5, False),
    ({}, None, False),
])
def test_qualifies(kw, luck, ok):
    w = fake_wf("x", **kw)
    assert qualifies(w, {"percentile": luck} if luck is not None else None, DEFAULT_RULES)[0] is ok


# ---------------------------------------------------------------- actions
def _df(n=60):
    return synthetic_prices("SIG", n, seed=1)


def _const_strategy(today, yesterday):
    def fn(df, **_):
        s = pd.Series(0.0, index=df.index)
        s.iloc[-2], s.iloc[-1] = yesterday, today
        return s
    return Strategy(fn)


@pytest.mark.parametrize("today,yesterday,action", [
    (1, 0, "BUY"), (0, 1, "SELL"), (1, 1, "HOLD"), (0, 0, "STAY OUT"),
    (1, 0.5, "ADD"), (0.5, 1, "REDUCE"), (-1, 0, "SELL SHORT"), (0, -1, "COVER"),
])
def test_actions(today, yesterday, action):
    df = _df()
    s = asset_signal("T", df, [fake_wf("A")], {"A": {"percentile": 0.9}}, {"A": _const_strategy(today, yesterday)})
    assert s.action == action
    if today > 0:
        assert s.stop < s.close
    if today < 0:
        assert s.stop > s.close


def test_no_qualified_means_cash():
    df = _df()
    s = asset_signal("T", df, [fake_wf("A", sharpe=-1)], {"A": {"percentile": 0.9}}, {"A": _const_strategy(1, 1)})
    assert s.action == "STAY OUT" and s.exposure == 0 and s.rejected == 1


def test_ensemble_averages_votes():
    df = _df()
    s = asset_signal("T", df, [fake_wf("A"), fake_wf("B")], {"A": {"percentile": .9}, "B": {"percentile": .9}},
                     {"A": _const_strategy(1, 1), "B": _const_strategy(0, 0)})
    assert s.exposure == pytest.approx(0.5)


def test_allocate_cap_and_risk_parity():
    calm = synthetic_prices("C", 200, seed=1, vol=0.1)
    wild = synthetic_prices("W", 200, seed=2, vol=0.8)
    sigs = [Signal("C", "d", 1, "BUY", 1.0), Signal("W", "d", 1, "BUY", 1.0)]
    out = allocate(sigs, {"C": calm, "W": wild}, {"max_weight": 0.4})
    w = {s.ticker: s.target_weight for s in out}
    assert w["C"] == pytest.approx(0.4) and w["W"] < w["C"]
    assert sum(abs(v) for v in w.values()) <= 1


# ---------------------------------------------------------------- paper broker
def test_paper_buy_sell_fees(tmp_path):
    b = PaperBroker(str(tmp_path), 1000, fee=0.01, slippage=0.0)
    b.submit("X", 5, 100)
    assert b.cash() == pytest.approx(1000 - 500 - 5)
    b.submit("X", -5, 110)
    assert b.cash() == pytest.approx(495 + 550 - 5.5)
    assert b.positions() == {}


def test_paper_no_overspend_no_short(tmp_path):
    b = PaperBroker(str(tmp_path), 1000, fee=0.001, slippage=0.0)
    b.submit("X", 100, 100)                # wants $10,000 with only $1,000
    assert b.cash() >= -1e-6 and b.positions()["X"] < 10
    b.submit("X", -1000, 100)              # sell more than owned -> just closes
    assert b.positions().get("X", 0) == 0


def test_paper_persists_and_resets(tmp_path):
    b = PaperBroker(str(tmp_path), 1000, fee=0, slippage=0)
    b.submit("X", 2, 100); b.save()
    b2 = PaperBroker(str(tmp_path), 999)
    assert b2.positions() == {"X": 2} and b2.cash() == pytest.approx(800)
    b2.reset(500)
    assert PaperBroker(str(tmp_path)).cash() == 500


# ---------------------------------------------------------------- rebalance
def test_rebalance_reaches_targets_and_is_idempotent(tmp_path):
    b = PaperBroker(str(tmp_path), 10_000, fee=0, slippage=0)
    plan = [Signal("A", "d", 100.0, "BUY", 1, target_weight=0.3, stop=90.0),
            Signal("B", "d", 50.0, "BUY", 1, target_weight=0.2, stop=45.0)]
    rebalance(b, plan, {"rebalance_threshold": 0.02})
    assert b.positions()["A"] * 100 == pytest.approx(3000)
    assert b.positions()["B"] * 50 == pytest.approx(2000)
    assert rebalance(b, plan, {"rebalance_threshold": 0.02}) == []


def test_rebalance_stop_loss_exit(tmp_path):
    b = PaperBroker(str(tmp_path), 10_000, fee=0, slippage=0)
    rebalance(b, [Signal("A", "d", 100.0, "BUY", 1, target_weight=0.5, stop=90.0)], {})
    fills = rebalance(b, [Signal("A", "d", 85.0, "HOLD", 1, target_weight=0.0)], {})
    assert any("stop-loss" in f["note"] for f in fills)
    assert b.positions() == {}


def test_rebalance_sell_when_target_zero(tmp_path):
    b = PaperBroker(str(tmp_path), 10_000, fee=0, slippage=0)
    rebalance(b, [Signal("A", "d", 100.0, "BUY", 1, target_weight=0.01)], {"rebalance_threshold": 0.0})
    rebalance(b, [Signal("A", "d", 100.0, "SELL", 0, target_weight=0.0)], {"rebalance_threshold": 0.5})
    assert b.positions() == {}


# ---------------------------------------------------------------- end to end
def test_trade_cli_end_to_end(tmp_path):
    cfg = json.load(open(trade.os.path.join(trade.HERE, "config.json")))
    cfg["tickers"] = ["E2EA", "E2EB-USD"]
    cfg["use_ai_model"] = False
    cfg["paper"]["account_dir"] = str(tmp_path / "acct")
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps(cfg))
    assert trade.main_cli(["--config", str(cfg_path), "--offline", "--execute", "--no-report"]) == 0
    assert trade.main_cli(["--config", str(cfg_path), "--status"]) == 0
    state = json.load(open(tmp_path / "acct" / "account.json"))
    assert state["cash"] >= 0 and state["history"]


def test_csv_loading(tmp_path):
    from stock_analyzer.data import load_prices
    p = tmp_path / "X.csv"
    p.write_text("Date,Close\n2020-01-02,10\n2020-01-03,11\n2020-01-06,12\n")
    df, src = load_prices(str(p))
    assert src == "csv" and list(df.columns) == ["Open", "High", "Low", "Close", "Volume"]
    assert df["High"].tolist() == [10, 11, 12]

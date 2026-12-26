"""Fixture = a real SEC Form 4 (Borr Drilling, accession 0001628280-26-066045, filed 2026-10-16).
Expected values cross-checked against the TradeStar Insider feed for the same accession:
500,000 shares @ 4.5983 = $2,299,150, director, code P, not an offering, no 10b5-1 plan."""
import os
from datetime import date, timedelta

import pytest

from stock_analyzer.insider import insider_activity, parse_form4, summarise

FIX = os.path.join(os.path.dirname(__file__), "fixtures", "form4_borr_troim.xml")


def real_xml():
    return open(FIX).read()


def test_parse_real_form4_matches_tradestar():
    rows = parse_form4(real_xml(), "u", "4")
    assert len(rows) == 1
    r = rows[0]
    assert r["code"] == "P" and r["side"] == "BUY"
    assert r["shares"] == 500000 and r["price"] == pytest.approx(4.5983)
    assert r["value_usd"] == pytest.approx(2_299_150)
    assert r["role"] == "Director" and r["insider"] == "Troim Tor Olav"
    assert not r["offering_context"] and not r["plan_10b5_1"] and not r["foreign_currency"]
    assert r["owned_after"] == 40117808 and r["date"] == "2026-10-15"


def _variant(code="P", footnote="", plan="0"):
    x = real_xml().replace("<transactionCode>P</transactionCode>", f"<transactionCode>{code}</transactionCode>")
    x = x.replace("<aff10b5One>0</aff10b5One>", f"<aff10b5One>{plan}</aff10b5One>")
    return x.replace("Drew Holdings Ltd. is wholly", footnote + " Drew Holdings Ltd. is wholly")


def test_flags_offering_plan_currency_and_ignores_other_codes():
    assert parse_form4(_variant(footnote="Shares purchased in the initial public offering."))[0]["offering_context"]
    assert parse_form4(_variant(plan="1"))[0]["plan_10b5_1"]
    fx = parse_form4(_variant(footnote="Price stated in BRL."))[0]
    assert fx["foreign_currency"] and fx["value_usd"] is None
    assert parse_form4(_variant(code="A")) == []      # grants/awards ignored
    assert parse_form4(_variant(code="S"))[0]["side"] == "SELL"
    assert parse_form4(real_xml(), form_type="4/A")[0]["amendment"]


def _t(who, side="BUY", days_ago=3, value=1e5, url=None, shares=100, price=10.0, **kw):
    base = {"date": (date.today() - timedelta(days=days_ago)).isoformat(), "insider": who, "side": side,
            "value_usd": value, "offering_context": False, "plan_10b5_1": False, "filing_url": url or who,
            "shares": shares, "price": price}
    base.update(kw)
    return base


def test_summary_cluster_and_exclusions():
    s = summarise([_t("A"), _t("B"), _t("C", offering_context=True), _t("D", plan_10b5_1=True), _t("E", "SELL", value=5e5)])
    assert s["cluster"] and s["buys"] == 2 and s["buy_value"] == 2e5
    assert s["sells"] == 1 and s["excluded"] == 2


def test_summary_old_buys_are_not_a_cluster():
    s = summarise([_t("A", days_ago=3), _t("B", days_ago=60)])
    assert not s["cluster"] and s["buys"] == 2


def test_paired_buy_and_sell_in_same_filing_excluded():
    s = summarise([_t("A", url="f1"), _t("A", "SELL", url="f1"), _t("B")])
    assert s["buys"] == 1 and s["sells"] == 0 and s["buyers"] == ["B"]


def test_non_us_and_offline_return_none():
    assert insider_activity("BTC-USD") is None
    assert insider_activity("2222.SR") is None
    assert insider_activity("NOCACHE_TICKER_ZZ", offline=True) is None

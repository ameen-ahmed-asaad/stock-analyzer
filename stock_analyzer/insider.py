"""Insider activity from SEC EDGAR Form 4 filings (free, official, no API key).

What it reports for a US-listed ticker over the last `days`:
  * open-market BUYS by insiders (transaction code P)  - the interesting signal
  * open-market SELLS (code S)                          - context only (insiders sell for many reasons)
  * cluster buying: 2+ different insiders buying within 30 days

Caveats handled (same ones the TradeStar Insider feed flags):
  * code P is not always an open-market buy: it can be an IPO / offering / private-placement
    allocation -> flagged `offering_context` when the footnotes say so, and excluded from totals;
  * trades under a pre-planned 10b5-1 plan are flagged (less informative);
  * prices filed in a non-USD currency are flagged and not summed as dollars;
  * amendments (4/A) are kept but marked.
SEC asks automated tools to send a User-Agent with a contact e-mail: set "sec_contact" in config.json.
This is CONTEXT for the report, not a trading signal that has been backtested.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.request
import xml.etree.ElementTree as ET
from datetime import date, datetime, timedelta

from .data import CACHE_DIR

OFFERING_WORDS = re.compile(r"\b(initial public offering|ipo|underwrit|private placement|public offering|"
                            r"offering price|subscription agreement|registered direct)\b", re.I)
CURRENCY_HINT = re.compile(r"\b(BRL|EUR|GBP|CAD|NOK|SEK|JPY|CHF|AUD|reais|euros?|pounds?|kroner)\b", re.I)

_last_call = [0.0]


def _ua(contact: str | None) -> dict:
    who = contact or "StockAnalyzer educational tool (set sec_contact in config.json)"
    return {"User-Agent": who, "Accept-Encoding": "identity"}


def _get(url: str, contact: str | None, timeout: float = 15) -> bytes:
    wait = 0.15 - (time.time() - _last_call[0])  # stay well under SEC's 10 requests/second
    if wait > 0:
        time.sleep(wait)
    _last_call[0] = time.time()
    req = urllib.request.Request(url, headers=_ua(contact))
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def ticker_to_cik(ticker: str, contact: str | None = None) -> str | None:
    path = os.path.join(CACHE_DIR, "sec_company_tickers.json")
    data = None
    if os.path.exists(path) and time.time() - os.path.getmtime(path) < 7 * 86400:
        with open(path) as f:
            data = json.load(f)
    if data is None:
        data = json.loads(_get("https://www.sec.gov/files/company_tickers.json", contact))
        os.makedirs(CACHE_DIR, exist_ok=True)
        with open(path, "w") as f:
            json.dump(data, f)
    t = ticker.upper().replace("-", ".")
    for row in data.values():
        if row.get("ticker", "").upper() in (t, ticker.upper()):
            return str(row["cik_str"]).zfill(10)
    return None


def _txt(node, path):
    el = node.find(path)
    return el.text.strip() if el is not None and el.text else None


def _num(node, path):
    v = _txt(node, path)
    try:
        return float(v) if v not in (None, "") else None
    except ValueError:
        return None


def parse_form4(xml_text: str, filing_url: str = "", form_type: str = "4") -> list[dict]:
    """Return one dict per non-derivative P or S transaction in a Form 4 XML document."""
    root = ET.fromstring(xml_text)
    owner = _txt(root, "reportingOwner/reportingOwnerId/rptOwnerName") or "?"
    rel = root.find("reportingOwner/reportingOwnerRelationship")
    roles = []
    if rel is not None:
        if _txt(rel, "isDirector") in ("1", "true"):
            roles.append("Director")
        if _txt(rel, "isOfficer") in ("1", "true"):
            roles.append(_txt(rel, "officerTitle") or "Officer")
        if _txt(rel, "isTenPercentOwner") in ("1", "true"):
            roles.append("10% owner")
    footnotes = " ".join((f.text or "") for f in root.iter("footnote"))
    remarks = _txt(root, "remarks") or ""
    plan_flag = _txt(root, "aff10b5One") in ("1", "true") or "10b5-1" in footnotes
    offering = bool(OFFERING_WORDS.search(footnotes + " " + remarks))
    foreign_ccy = bool(CURRENCY_HINT.search(footnotes + " " + remarks))
    rows = []
    for tx in root.iter("nonDerivativeTransaction"):
        code = _txt(tx, "transactionCoding/transactionCode")
        if code not in ("P", "S"):
            continue
        shares = _num(tx, "transactionAmounts/transactionShares/value") or 0.0
        price = _num(tx, "transactionAmounts/transactionPricePerShare/value")
        value = shares * price if (price is not None and not foreign_ccy) else None
        rows.append({
            "date": _txt(tx, "transactionDate/value"), "insider": owner, "role": ", ".join(roles) or "-",
            "code": code, "side": "BUY" if code == "P" else "SELL", "shares": shares, "price": price,
            "value_usd": value, "owned_after": _num(tx, "postTransactionAmounts/sharesOwnedFollowingTransaction/value"),
            "plan_10b5_1": plan_flag, "offering_context": offering and code == "P",
            "foreign_currency": foreign_ccy, "amendment": form_type.upper().startswith("4/A"),
            "filing_url": filing_url,
        })
    return rows


def fetch_insider_trades(ticker: str, days: int = 90, contact: str | None = None,
                         max_filings: int = 40) -> list[dict]:
    cik = ticker_to_cik(ticker, contact)
    if not cik:
        return []
    subs = json.loads(_get(f"https://data.sec.gov/submissions/CIK{cik}.json", contact))
    rec = subs["filings"]["recent"]
    cutoff = date.today() - timedelta(days=days)
    out, n = [], 0
    for form, acc, doc, fdate in zip(rec["form"], rec["accessionNumber"], rec["primaryDocument"], rec["filingDate"]):
        if form not in ("4", "4/A"):
            continue
        if datetime.strptime(fdate, "%Y-%m-%d").date() < cutoff:
            break  # filings are newest-first
        n += 1
        if n > max_filings:
            break
        raw_doc = doc.split("/")[-1]  # strip the xsl rendering folder -> raw XML
        base = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc.replace('-', '')}"
        try:
            xml_text = _get(f"{base}/{raw_doc}", contact).decode("utf-8", "replace")
            out += parse_form4(xml_text, f"{base}/{acc}-index.htm", form)
        except Exception as exc:
            print(f"[insider] skip {acc}: {exc}")
    return [r for r in out if r["date"] and r["date"] >= cutoff.isoformat()]


def _paired(trades: list[dict]) -> set:
    """(filing, insider) pairs where the same filing reports a matching buy AND sell (same shares and price):
    usually an internal transfer or a same-day round trip, not a real bet on the stock."""
    out = set()
    by = {}
    for t in trades:
        by.setdefault((t["filing_url"], t["insider"]), []).append(t)
    for key, rows in by.items():
        b = {(r["shares"], r["price"]) for r in rows if r["side"] == "BUY"}
        s_ = {(r["shares"], r["price"]) for r in rows if r["side"] == "SELL"}
        if b & s_:
            out.add(key)
    return out


def summarise(trades: list[dict], cluster_days: int = 30) -> dict:
    paired = _paired(trades)
    for t in trades:
        t["paired_with_sale"] = (t["filing_url"], t["insider"]) in paired
    trades = [t for t in trades if not t["paired_with_sale"]] + []
    buys = [t for t in trades if t["side"] == "BUY" and not t["offering_context"]]
    sells = [t for t in trades if t["side"] == "SELL"]
    real_buys = [t for t in buys if not t["plan_10b5_1"]]
    buy_val = sum(t["value_usd"] or 0 for t in real_buys)
    sell_val = sum(t["value_usd"] or 0 for t in sells)
    recent_cut = (date.today() - timedelta(days=cluster_days)).isoformat()
    cluster_people = {t["insider"] for t in real_buys if t["date"] >= recent_cut}
    cluster = len(cluster_people) >= 2
    if cluster:
        label = f"Cluster buying: {len(cluster_people)} insiders bought in the last {cluster_days} days"
    elif real_buys:
        label = f"{len({t['insider'] for t in real_buys})} insider(s) bought on the open market"
    elif sells:
        label = "Only insider selling (common - often taxes, diversification or planned sales)"
    else:
        label = "No insider buying or selling filed"
    return {"buys": len(real_buys), "buy_value": round(buy_val, 2), "buyers": sorted({t["insider"] for t in real_buys}),
            "sells": len(sells), "sell_value": round(sell_val, 2), "cluster": cluster, "label": label,
            "excluded": len([t for t in trades if t["offering_context"] or (t["side"] == "BUY" and t["plan_10b5_1"])])
                        + 2 * len(paired),
            "latest": sorted(real_buys, key=lambda t: t["date"], reverse=True)[:5]}


def insider_activity(ticker: str, days: int = 90, contact: str | None = None, offline: bool = False,
                     max_age_hours: float = 20) -> dict | None:
    """Cached wrapper. Returns None for non-US / crypto / unknown tickers or when offline with no cache."""
    if "-" in ticker and ticker.upper().endswith(("USD", "USDT", "EUR", "BTC", "ETH")):
        return None
    if "." in ticker and not ticker.upper().endswith((".A", ".B")):
        return None
    path = os.path.join(CACHE_DIR, f"insider_{ticker.upper()}_{days}d.json")
    if os.path.exists(path) and (offline or time.time() - os.path.getmtime(path) < max_age_hours * 3600):
        with open(path) as f:
            return json.load(f)
    if offline:
        return None
    try:
        trades = fetch_insider_trades(ticker, days, contact)
    except Exception as exc:
        print(f"[insider] {ticker}: {exc}")
        return None
    res = summarise(trades)
    res["as_of"] = date.today().isoformat()
    os.makedirs(CACHE_DIR, exist_ok=True)
    with open(path, "w") as f:
        json.dump(res, f, indent=1, default=str)
    return res

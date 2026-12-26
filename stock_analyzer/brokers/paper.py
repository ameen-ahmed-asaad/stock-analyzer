"""Local paper-trading account: fake money, real bookkeeping. State lives in JSON/CSV files."""
from __future__ import annotations

import csv
import json
import os
from datetime import datetime

from .base import Broker


class PaperBroker(Broker):
    def __init__(self, account_dir: str = "paper_account", starting_cash: float = 10_000.0,
                 fee: float = 0.001, slippage: float = 0.0005, allow_short: bool = False):
        self.dir = account_dir
        self.fee, self.slippage, self.allow_short = fee, slippage, allow_short
        os.makedirs(self.dir, exist_ok=True)
        self.state_path = os.path.join(self.dir, "account.json")
        self.log_path = os.path.join(self.dir, "trades.csv")
        if os.path.exists(self.state_path):
            with open(self.state_path) as f:
                self.state = json.load(f)
        else:
            self.state = {"cash": float(starting_cash), "positions": {}, "stops": {},
                          "created": datetime.now().isoformat(timespec="seconds"), "history": []}

    def cash(self) -> float:
        return float(self.state["cash"])

    def positions(self) -> dict[str, float]:
        return {t: float(q) for t, q in self.state["positions"].items() if abs(q) > 1e-12}

    def submit(self, ticker: str, qty: float, price: float, note: str = "") -> dict:
        if qty == 0:
            return {}
        current = self.state["positions"].get(ticker, 0.0)
        if not self.allow_short and current + qty < -1e-9:
            qty = -current  # never go below zero when shorting is off
            if qty == 0:
                return {}
        fill = price * (1 + self.slippage if qty > 0 else 1 - self.slippage)
        value = qty * fill
        fee = abs(value) * self.fee
        if qty > 0 and value + fee > self.state["cash"] + 1e-9:  # no margin: shrink to what cash allows
            qty = self.state["cash"] / (fill * (1 + self.fee))
            value, fee = qty * fill, qty * fill * self.fee
            if qty <= 0:
                return {}
        self.state["cash"] -= value + fee
        self.state["positions"][ticker] = current + qty
        if abs(self.state["positions"][ticker]) < 1e-12:
            self.state["positions"].pop(ticker)
            self.state["stops"].pop(ticker, None)
        rec = {"time": datetime.now().isoformat(timespec="seconds"), "ticker": ticker,
               "side": "BUY" if qty > 0 else "SELL", "qty": round(qty, 8), "price": round(fill, 6),
               "value": round(value, 2), "fee": round(fee, 2), "note": note}
        new = not os.path.exists(self.log_path) or os.path.getsize(self.log_path) == 0
        with open(self.log_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rec))
            if new:
                w.writeheader()
            w.writerow(rec)
        return rec

    def set_stop(self, ticker: str, stop: float | None) -> None:
        if stop is None:
            self.state["stops"].pop(ticker, None)
        else:
            self.state["stops"][ticker] = float(stop)

    def stops(self) -> dict[str, float]:
        return dict(self.state.get("stops", {}))

    def record_equity(self, date: str, equity: float) -> None:
        hist = [h for h in self.state["history"] if h["date"] != date]
        hist.append({"date": date, "equity": round(equity, 2)})
        self.state["history"] = sorted(hist, key=lambda h: h["date"])

    def reset(self, starting_cash: float) -> None:
        """Start over: empty account and an empty trade log."""
        self.state = {"cash": float(starting_cash), "positions": {}, "stops": {},
                      "created": datetime.now().isoformat(timespec="seconds"), "history": []}
        with open(self.log_path, "w") as f:
            f.write("")
        self.save()

    def save(self) -> None:
        tmp = self.state_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.state, f, indent=2)
        os.replace(tmp, self.state_path)

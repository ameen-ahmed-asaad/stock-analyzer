"""Broker adapters. To trade on a real platform later, add ONE file here implementing Broker
(e.g. binance_testnet.py) and select it in config.json -> "broker". Nothing else changes."""
from .base import Broker
from .paper import PaperBroker


def get_broker(cfg: dict) -> Broker:
    name = cfg.get("broker", "paper")
    if name == "paper":
        p = cfg.get("paper", {})
        return PaperBroker(p.get("account_dir", "paper_account"), p.get("starting_cash", 10_000),
                           p.get("fee", cfg.get("fee", 0.001)), p.get("slippage", 0.0005),
                           allow_short=cfg.get("short", False))
    raise ValueError(f"Unknown broker '{name}'. Only 'paper' is built in; real platforms are added as new adapters.")

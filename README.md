# Stock Analyzer

A learning project in Python that tests trading strategies on stocks and crypto, and checks whether a good result is real or just luck. It uses paper money only.

## Why I built it

A strategy can look great on past prices because its settings were tuned to fit them. So this tool tunes each strategy on two years of prices, then trades the next six months, which it has not seen. It moves forward and repeats. Only the unseen results count.

## What it does

- Downloads prices from Yahoo Finance, with backup sources
- Tests classic strategies, such as moving averages, MACD, RSI, Bollinger and Donchian breakouts
- Compares each strategy with the same trades on random dates, to measure luck
- Trains a small machine learning model on past data only
- Makes an interactive HTML report with charts and signals
- Runs a daily paper account that stays in cash when no strategy passes the rules
- Shows recent insider trades from official SEC filings

## Run it

You need Python 3.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py AAPL MSFT
```

The report opens in your browser. More examples:

```bash
python main.py --preset crypto      # Bitcoin, Ethereum and others
python main.py AAPL --offline       # no internet
python trade.py                     # today's plan, nothing is traded
python trade.py --execute           # apply the plan to the paper account
```

On a Mac you can double-click `run.command` or `trade.command` instead.

## How it checks itself

```bash
python validate.py                  # run every strategy on random prices
python -m pytest                    # 117 tests
```

Random prices have no pattern to find. If a strategy still shows strong unseen results on them, the tool has a mistake.

## Folders

| Path | What is inside |
|---|---|
| `stock_analyzer/` | Data, indicators, strategies, backtests and reports |
| `stock_analyzer/brokers/` | The paper account |
| `MT5/` | A separate MetaTrader 5 experiment |
| `tests/` | Tests |
| `config.json` | Assets, rules and starting cash |

Full guide in Arabic: [docs/guide-ar.md](docs/guide-ar.md)

Not financial advice. It does not place real orders.

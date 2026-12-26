Real historical prices for offline testing, from the public plotly/datasets repository on GitHub
(https://github.com/plotly/datasets): stockdata.csv and finance-charts-apple.csv.
*_close.csv files contain daily closes only (Open/High/Low are set equal to Close, Volume 0),
so indicators that need intraday range (ATR, ADX, Stochastic, Keltner) are approximations on these files.
Use them with:  python3 main.py --csv sample_data/AAPL_2007_2016_close.csv

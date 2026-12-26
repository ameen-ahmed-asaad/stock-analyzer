"""Machine-learning strategy: regularised logistic regression on indicator features.

Strictly causal ("no peeking"):
  * features at bar t use only data up to t;
  * the label of row i is "did price rise over the next `horizon` bars", which is only KNOWN at
    bar i + horizon, so a model fitted at bar t trains on rows i <= t - horizon;
  * the model is re-fitted every `refit` bars on an expanding window and only predicts forward.
Pure numpy - no scikit-learn needed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .indicators import adx, bollinger, macd, rsi, sma, stochastic

FEATURES = ["ret1", "ret5", "ret20", "rsi", "macd_h", "dist50", "dist200", "adx", "stoch", "vol20", "bb_pct"]


def features(df: pd.DataFrame) -> pd.DataFrame:
    c = df["Close"]
    b = bollinger(c)
    f = pd.DataFrame(index=df.index)
    f["ret1"] = c.pct_change()
    f["ret5"] = c.pct_change(5)
    f["ret20"] = c.pct_change(20)
    f["rsi"] = rsi(c) / 100 - 0.5
    f["macd_h"] = macd(c)["MACD_Hist"] / c
    f["dist50"] = c / sma(c, 50) - 1
    f["dist200"] = c / sma(c, 200) - 1
    f["adx"] = adx(df)["ADX"] / 100
    f["stoch"] = stochastic(df)["STOCH_K"] / 100 - 0.5
    f["vol20"] = f["ret1"].rolling(20).std()
    f["bb_pct"] = (c - b["BB_Lower"]) / (b["BB_Upper"] - b["BB_Lower"]) - 0.5
    return f.replace([np.inf, -np.inf], np.nan)


def fit_logistic(X: np.ndarray, y: np.ndarray, l2: float = 1.0, iters: int = 300, lr: float = 0.1) -> np.ndarray:
    """Gradient descent with L2 penalty. X must already include a bias column."""
    # macOS's Accelerate BLAS can emit spurious "divide by zero / overflow in matmul" warnings;
    # inputs are cleaned and clipped, so silence them and guard against any non-finite result.
    X = np.nan_to_num(np.clip(X, -10, 10))
    w = np.zeros(X.shape[1])
    n = len(y)
    with np.errstate(all="ignore"):
        for _ in range(iters):
            p = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30)))
            grad = X.T @ (p - y) / n
            grad[1:] += l2 * w[1:] / n
            w -= lr * grad
    return np.nan_to_num(w)


def ml_signal(df: pd.DataFrame, horizon: int = 5, threshold: float = 0.55, refit: int = 63,
              min_train: int = 400, l2: float = 5.0) -> tuple[pd.Series, pd.Series]:
    """Return (position, probability). Position = 1 when P(up over `horizon`) > threshold."""
    F = features(df)
    fwd = df["Close"].shift(-horizon) / df["Close"] - 1
    y_all = (fwd > 0).astype(float)
    valid = F.notna().all(axis=1).to_numpy()
    Xraw = F.to_numpy()
    n = len(df)
    prob = np.full(n, np.nan)
    t = min_train
    while t < n:
        train_end = t - horizon  # last row whose label is known at bar t-1
        rows = np.where(valid[:train_end])[0]
        block = slice(t, min(t + refit, n))
        if len(rows) >= 150:
            X = Xraw[rows]
            mu, sd = X.mean(0), X.std(0)
            sd[sd == 0] = 1
            Xs = np.c_[np.ones(len(rows)), (X - mu) / sd]
            w = fit_logistic(Xs, y_all.to_numpy()[rows], l2)
            Xb = Xraw[block]
            ok = valid[block]
            Xbs = np.c_[np.ones(len(Xb)), np.clip((np.nan_to_num(Xb) - mu) / sd, -10, 10)]
            with np.errstate(all="ignore"):
                pb = 1 / (1 + np.exp(-np.clip(Xbs @ w, -30, 30)))
            pb[~ok] = np.nan
            prob[block] = pb
        t += refit
    prob_s = pd.Series(prob, index=df.index)
    pos = (prob_s > threshold).astype(float)
    return pos, prob_s


def ml_strategy(df, horizon=5, threshold=0.55, stop=0.0):
    from .strategies import apply_atr_stop
    pos, _ = ml_signal(df, horizon, threshold)
    return apply_atr_stop(df, pos, stop)



import numpy as np
import pandas as pd


def calculate_rsi(close, period=14):
    change = close.diff()
    gain = change.clip(lower=0)
    loss = -change.clip(upper=0)
    average_gain = gain.rolling(period).mean()
    average_loss = loss.rolling(period).mean()
    relative_strength = average_gain / (average_loss + 1e-10)
    return 100 - (100 / (1 + relative_strength))


def calculate_atr(stock, period=14):
    previous_close = stock["close"].shift(1)
    high_low = stock["high"] - stock["low"]
    high_previous_close = (stock["high"] - previous_close).abs()
    low_previous_close = (stock["low"] - previous_close).abs()
    true_range = pd.concat([high_low, high_previous_close, low_previous_close],axis=1,).max(axis=1)
    return true_range.rolling(period).mean()


def calculate_stochastic(stock, k_period=14, d_period=3):
    low_min = stock["low"].rolling(k_period).min()
    high_max = stock["high"].rolling(k_period).max()
    k = 100 * (stock["close"] - low_min) / (high_max - low_min + 1e-10)
    d = k.rolling(d_period).mean()
    return k, d


def calculate_obv(close, volume):
    direction = np.sign(close.diff()).fillna(0)
    return (direction * volume).cumsum()

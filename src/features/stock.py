import pandas as pd

from features.indicators import (
    calculate_atr,
    calculate_obv,
    calculate_rsi,
    calculate_stochastic,
)


def add_stock_features(df):
    result = []
    for _, stock in df.groupby("symbol", group_keys=False, sort=False):
        stock = stock.copy()
        close = stock["close"]
        volume = stock["traded_quantity"]

        # Returns
        stock["return_1d"] = close.pct_change(1)
        stock["return_3d"] = close.pct_change(3)
        stock["return_5d"] = close.pct_change(5)
        stock["return_10d"] = close.pct_change(10)
        stock["return_20d"] = close.pct_change(20)
        stock["return_60d"] = close.pct_change(60)

        # Moving averages
        stock["sma_5"] = close.rolling(5).mean()
        stock["sma_10"] = close.rolling(10).mean()
        stock["sma_20"] = close.rolling(20).mean()
        stock["sma_50"] = close.rolling(50).mean()
        stock["sma_100"] = close.rolling(100).mean()
        stock["sma_200"] = close.rolling(200).mean()

        # Price vs moving averages
        stock["close_sma5"] = close / stock["sma_5"] - 1
        stock["close_sma20"] = close / stock["sma_20"] - 1
        stock["close_sma50"] = close / stock["sma_50"] - 1
        stock["close_sma100"] = close / stock["sma_100"] - 1
        stock["close_sma200"] = close / stock["sma_200"] - 1

        # EMA
        stock["ema_12"] = close.ewm(span=12, adjust=False).mean()
        stock["ema_26"] = close.ewm(span=26, adjust=False).mean()
        stock["ema12_distance"] = close / stock["ema_12"] - 1
        stock["ema26_distance"] = close / stock["ema_26"] - 1

        # RSI / ATR
        stock["rsi_14"] = calculate_rsi(close, 14)
        stock["atr_14"] = calculate_atr(stock, 14)
        stock["atr_percent"] = stock["atr_14"] / close

        # Volatility
        stock["volatility_5d"] = stock["return_1d"].rolling(5).std()
        stock["volatility_10d"] = stock["return_1d"].rolling(10).std()
        stock["volatility_20d"] = stock["return_1d"].rolling(20).std()
        stock["volatility_60d"] = stock["return_1d"].rolling(60).std()

        # Price structure
        stock["daily_range"] = (stock["high"] - stock["low"]) / close
        stock["body_size"] = (stock["close"] - stock["open"]) / stock["open"]
        stock["upper_wick"] = (stock["high"] - stock[["open", "close"]].max(axis=1)) / close
        stock["lower_wick"] = (stock[["open", "close"]].min(axis=1) - stock["low"]) / close

        # Volume
        stock["volume_change_1d"] = volume.pct_change(1)
        stock["volume_change_5d"] = volume.pct_change(5)
        stock["volume_sma_5"] = volume.rolling(5).mean()
        stock["volume_sma_20"] = volume.rolling(20).mean()
        stock["volume_ratio_5"] = volume / stock["volume_sma_5"]
        stock["volume_ratio_20"] = volume / stock["volume_sma_20"]

        # Turnover
        stock["turnover_change_1d"] = stock["traded_amount"].pct_change(1)
        stock["turnover_sma_20"] = stock["traded_amount"].rolling(20).mean()
        stock["turnover_ratio_20"] = (stock["traded_amount"] / stock["turnover_sma_20"])

        # Bollinger Bands
        middle = close.rolling(20).mean()
        standard_deviation = close.rolling(20).std()
        upper_band = middle + 2 * standard_deviation
        lower_band = middle - 2 * standard_deviation
        stock["bollinger_position"] = (close - lower_band) / (upper_band - lower_band + 1e-10)
        stock["bollinger_width"] = (upper_band - lower_band) / middle

        # MACD
        macd = stock["ema_12"] - stock["ema_26"]
        macd_signal = macd.ewm(span=9, adjust=False).mean()
        stock["macd"] = macd
        stock["macd_signal"] = macd_signal
        stock["macd_histogram"] = macd - macd_signal

        # Momentum
        stock["momentum_5d"] = close / close.shift(5) - 1
        stock["momentum_10d"] = close / close.shift(10) - 1
        stock["momentum_20d"] = close / close.shift(20) - 1
        stock["momentum_60d"] = close / close.shift(60) - 1

        # Rolling highs / lows
        stock["high_20d"] = close.rolling(20).max()
        stock["low_20d"] = close.rolling(20).min()
        stock["distance_high_20d"] = close / stock["high_20d"] - 1
        stock["distance_low_20d"] = close / stock["low_20d"] - 1
        stock["high_60d"] = close.rolling(60).max()
        stock["low_60d"] = close.rolling(60).min()
        stock["distance_high_60d"] = close / stock["high_60d"] - 1
        stock["distance_low_60d"] = close / stock["low_60d"] - 1

        # Stochastic oscillator
        stochastic_k, stochastic_d = calculate_stochastic(stock)
        stock["stochastic_k"] = stochastic_k
        stock["stochastic_d"] = stochastic_d

        # OBV trend (normalised over 20 days)
        obv = calculate_obv(close, volume)
        obv_sma = obv.rolling(20).mean()
        stock["obv_trend_20d"] = (obv - obv_sma) / (obv_sma.abs() + 1e-10)

        # Overnight gap
        stock["gap"] = stock["open"] / close.shift(1) - 1

        # Mean-reversion z-scores
        for window in (20, 60):
            mean = close.rolling(window).mean()
            sigma = close.rolling(window).std()
            stock[f"mean_rev_z_{window}d"] = (close - mean) / (sigma + 1e-10)

        # Return skewness
        stock["return_skew_20d"] = stock["return_1d"].rolling(20).skew()
        stock["return_skew_60d"] = stock["return_1d"].rolling(60).skew()

        # Volume-price correlation
        stock["vol_price_corr_20d"] = close.rolling(20).corr(volume)

        result.append(stock)

    return pd.concat(result, ignore_index=True)

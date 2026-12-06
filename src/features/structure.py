import pandas as pd


def add_structure_features(df):
    result = []
    for _, stock in df.groupby("symbol", group_keys=False, sort=False):
        stock = stock.copy()
        close = stock["close"]
        volume = stock["traded_quantity"]
        turnover = stock["traded_amount"]

        # 52-week position
        high_252 = close.rolling(252).max()
        low_252 = close.rolling(252).min()
        stock["dist_52w_high"] = close / high_252 - 1
        stock["dist_52w_low"] = close / low_252 - 1

        # Breakouts (1 = closing at/above trailing max)
        stock["breakout_20d"] = (close >= close.rolling(20).max().shift(1)).astype(float)
        stock["breakout_60d"] = (close >= close.rolling(60).max().shift(1)).astype(float)
        stock["breakdown_20d"] = (close <= close.rolling(20).min().shift(1)).astype(float)

        # Volume / turnover z-scores
        volume_mean = volume.rolling(20).mean()
        volume_std = volume.rolling(20).std()
        stock["volume_z_20"] = (volume - volume_mean) / (volume_std + 1e-10)
        turnover_mean = turnover.rolling(20).mean()
        turnover_std = turnover.rolling(20).std()
        stock["turnover_z_20"] = (turnover - turnover_mean) / (turnover_std + 1e-10)
        stock["volume_ratio_60"] = volume / volume.rolling(60).mean()

        # Liquidity level
        stock["turnover_sma_60"] = turnover.rolling(60).mean()
        stock["up_volume_20"] = (volume.where(stock["return_1d"] > 0, 0.0).rolling(20).sum()/ (volume.rolling(20).sum() + 1e-10))

        # Feature interactions
        if "momentum_5d" in stock.columns and "volume_ratio_5" in stock.columns:
            stock["momentum_volume_5d"] = (stock["momentum_5d"] * stock["volume_ratio_5"])
        if "rsi_14" in stock.columns and "volatility_20d" in stock.columns:
            stock["rsi_vol_interaction"] = (stock["rsi_14"] / 100.0) * stock["volatility_20d"]
        stock["breakout_volume"] = stock["breakout_20d"] * stock["volume_z_20"]

        result.append(stock)

    out = pd.concat(result, ignore_index=True)
    breakout_columns = ["breakout_20d", "breakout_60d", "breakdown_20d"]
    out[breakout_columns] = out[breakout_columns].fillna(0.0)
    return out

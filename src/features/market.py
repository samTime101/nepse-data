def add_market_features(df):
    daily = df.copy()
    daily["daily_return"] = daily.groupby("symbol")["close"].pct_change()

    market = (daily.groupby("published_date").agg(average_return=("daily_return", "mean"),median_return=("daily_return", "median"),total_volume=("traded_quantity", "sum"),total_turnover=("traded_amount", "sum"),number_of_stocks=("symbol", "nunique"),).reset_index())

    daily["advancing"] = (daily["daily_return"] > 0).astype(int)
    daily["declining"] = (daily["daily_return"] < 0).astype(int)
    breadth = (daily.groupby("published_date").agg(advancing_stocks=("advancing", "sum"),declining_stocks=("declining", "sum"),).reset_index())

    market = market.merge(breadth, on="published_date", how="left")
    market["advance_decline_ratio"] = market["advancing_stocks"] / (market["declining_stocks"] + 1)

    market = market.sort_values("published_date")
    market["market_return_5d"] = market["average_return"].rolling(5).sum()
    market["market_return_20d"] = market["average_return"].rolling(20).sum()
    market["market_volatility_20d"] = market["average_return"].rolling(20).std()
    market["turnover_change"] = market["total_turnover"].pct_change()

    total = market["advancing_stocks"] + market["declining_stocks"] + 1
    market["adv_pct"] = market["advancing_stocks"] / total
    market["breadth_net"] = (market["advancing_stocks"] - market["declining_stocks"]) / total
    market["participation"] = (market["advancing_stocks"] + market["declining_stocks"]) / (market["number_of_stocks"] + 1)

    for lag in (1, 3, 5, 10, 20):
        market[f"breadth_net_{lag}d"] = market["breadth_net"].rolling(lag).mean()
        market[f"adv_pct_{lag}d"] = market["adv_pct"].rolling(lag).mean()

    market["breadth_momentum"] = (market["breadth_net_5d"] - market["breadth_net_20d"])
    market["market_volatility_5d"] = market["average_return"].rolling(5).std()
    market["turnover_change_5d"] = market["total_turnover"].pct_change(5)
    market["market_trend_20d"] = market["market_return_20d"] / (market["market_volatility_20d"] + 1e-10)
    return df.merge(market, on="published_date", how="left")

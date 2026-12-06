import numpy as np
from features.definitions import CS_FEATURES

def add_cross_sectional_features(df):
    df = df.copy()
    grouped = df.groupby("published_date", sort=True)

    for raw, ranked in CS_FEATURES.items():
        if raw not in df.columns:
            continue
        if raw == "traded_amount":
            values = grouped[raw].transform(lambda series: np.log1p(series.clip(lower=0)))
            df[ranked] = values.groupby(df["published_date"]).rank(pct=True, method="average")
        else:
            df[ranked] = grouped[raw].transform(lambda series: series.rank(pct=True, method="average"))
    return df

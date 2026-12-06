

import json
from pathlib import Path

from features.definitions import SECTOR_BASES

MIN_SECTOR_SIZE = 5
SECTOR_MAP_PATH = Path(__file__).with_name("stockmap.json")


def load_sector_map(path=SECTOR_MAP_PATH):
    if not Path(path).exists():
        return {}

    with open(path, encoding="utf-8") as file:
        raw = json.load(file)

    mapping = {}
    for symbol, info in raw.items():
        if isinstance(info, dict) and info.get("sector"):
            mapping[str(symbol).upper()] = str(info["sector"])
    return mapping


def add_sector_features(df, sector_map=None):
    df = df.copy()
    sector_map = sector_map if sector_map is not None else load_sector_map()

    if not sector_map:
        for column in SECTOR_BASES.values():
            df[column] = 0.0
        df["sector_size"] = 0
        return df

    df["sector"] = df["symbol"].map(sector_map)
    available = {raw: rel for raw, rel in SECTOR_BASES.items() if raw in df.columns}

    grouped = df.groupby(["published_date", "sector"], sort=True)
    for raw, relative in available.items():
        sector_median = grouped[raw].transform("median")
        counts = grouped[raw].transform("size")
        market_median = df.groupby("published_date")[raw].transform("median")
        sector_median = sector_median.where(counts >= MIN_SECTOR_SIZE, market_median)
        df[relative] = df[raw] - sector_median

    df["sector_size"] = df.groupby(["published_date", "sector"])[
        "symbol"
    ].transform("size")
    df["sector_size"] = df["sector_size"].fillna(0).astype(int)
    return df.drop(columns=["sector"])

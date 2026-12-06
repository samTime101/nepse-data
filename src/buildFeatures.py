# FROM https://github.com/samTime101/nepse-ml
"""Build the full NEPSE feature dataset from cleaned/data.csv."""

from pathlib import Path

import numpy as np
import pandas as pd

from cleaning.export import export_feature_data
from features.cross_sectional import add_cross_sectional_features
from features.definitions import FEATURES
from features.market import add_market_features
from features.sector import add_sector_features
from features.stock import add_stock_features
from features.structure import add_structure_features

ROOT_DIR = Path(__file__).resolve().parent.parent
CLEANED_DIR = ROOT_DIR / "cleaned"
DATA_PATH = CLEANED_DIR / "data.csv"


def load_clean_data(path=DATA_PATH):
    if not Path(path).exists():
        raise FileNotFoundError(
            f"{path} does not exist; run cleanData.py before buildFeatures.py"
        )

    df = pd.read_csv(path)
    df["published_date"] = pd.to_datetime(df["published_date"])
    return df.sort_values(["symbol", "published_date"]).reset_index(drop=True)


def build_features(df):
    df = add_stock_features(df)
    df = add_market_features(df)
    df = add_structure_features(df)
    df = add_sector_features(df)
    df = add_cross_sectional_features(df)
    df = df.replace([np.inf, -np.inf], np.nan)

    missing_features = [feature for feature in FEATURES if feature not in df.columns]
    if missing_features:
        raise ValueError(f"Missing features after build: {missing_features}")

    return df


def main():
    df = load_clean_data()
    print(f"Loaded {len(df):,} cleaned rows from {DATA_PATH}")

    features = build_features(df)
    output_path = export_feature_data(features, CLEANED_DIR)
    print(
        f"Wrote {len(features):,} rows x {len(features.columns):,} columns "
        f"to {output_path}"
    )


if __name__ == "__main__":
    main()

"""Train the 1-day LightGBM LambdaRank model on cleaned/features.csv.

Ported from nepse-ml/train.py (kept there for local experiments). Saves
models/lambdarank_1d.pkl; run testRanker.py to evaluate and predict.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRanker, early_stopping, log_evaluation

from features.definitions import FEATURES

ROOT_DIR = Path(__file__).resolve().parent.parent
FEATURES_PATH = ROOT_DIR / "cleaned" / "features.csv"
MODEL_PATH = ROOT_DIR / "models" / "lambdarank_1d.pkl"

HORIZON = "1D"
HORIZON_DAYS = 1
TARGET_WINDOW = f"close(d) -> close(d+{HORIZON_DAYS})"


def load_features(extra_columns=()):
    if not FEATURES_PATH.exists():
        raise SystemExit(f"{FEATURES_PATH} does not exist; build features.csv first.")

    columns = list(dict.fromkeys(["published_date", "symbol", "close", *extra_columns, *FEATURES]))
    df = pd.read_csv(
        FEATURES_PATH,
        usecols=columns,
        parse_dates=["published_date"],
    )
    # mergesort so that the order of equal elements is preserved
    return df.sort_values(["symbol", "published_date"], kind="mergesort")


def add_targets(df):
    future_close = df.groupby("symbol", sort=False)["close"].shift(-HORIZON_DAYS)
    future_return = future_close / df["close"] - 1
    # rank the future returns within each date to get a percentile rank (0-1) for each stock
    rank_pct = future_return.groupby(df["published_date"]).transform(
        lambda values: values.rank(pct=True, method="average")
    )

    targets = pd.DataFrame(
        {"target_return": future_return, "target_rank_pct": rank_pct},
        index=df.index,
    )
    return pd.concat([df, targets], axis=1)


def split_data(df):
    dates = np.sort(df["published_date"].unique())
    total = len(dates)
    train_count = int(total * 0.70)  # 0 to 70% of the dates for training
    validation_count = int(total * 0.85)  # 70 to 85% for validation, rest for testing

    train_end = dates[train_count - 1]
    validation_start = dates[train_count]  # one-session gap
    validation_end = dates[validation_count - 1]
    test_start = dates[validation_count]  # one-session gap

    train = df[df["published_date"] <= train_end].copy()
    validation = df[
        (df["published_date"] > validation_start)
        & (df["published_date"] <= validation_end)
    ].copy()
    test = df[df["published_date"] > test_start].copy()
    return train, validation, test, pd.Timestamp(test_start)


def main():
    print("Loading features...")
    df = add_targets(load_features())
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=[*FEATURES, "target_return", "target_rank_pct"]).copy()

    train, validation, test, test_start = split_data(df)
    # sort by date so that chronological early stopping works correctly
    train = train.sort_values("published_date").reset_index(drop=True)
    validation = validation.sort_values("published_date").reset_index(drop=True)
    # relevance labels: per-date percentile scaled to integers 0-100 for LGBMRanker
    train_labels = (train["target_rank_pct"] * 100).round().clip(0, 100).astype(int)
    validation_labels = (
        (validation["target_rank_pct"] * 100).round().clip(0, 100).astype(int)
    )
    train_groups = train.groupby("published_date").size().tolist()
    validation_groups = validation.groupby("published_date").size().tolist()

    print(f"Train: {len(train):,} rows")
    print(f"Validation: {len(validation):,} rows")
    print(f"Test: {len(test):,} rows, starts {test_start.date()}")

    ranker = LGBMRanker(
        objective="lambdarank",
        n_estimators=3000,
        learning_rate=0.02,
        num_leaves=63,
        min_child_samples=20,
        subsample=0.7,
        subsample_freq=1,
        colsample_bytree=0.7,
        reg_alpha=0.1,
        reg_lambda=2.0,
        label_gain=list(range(101)),
        random_state=42,
        n_jobs=-1,
        verbosity=-1,
    )
    ranker.fit(
        train[FEATURES],
        train_labels,
        group=train_groups,
        eval_X=validation[FEATURES],
        eval_y=validation_labels,
        eval_group=[validation_groups],
        eval_at=[5, 10],
        callbacks=[early_stopping(50, verbose=False), log_evaluation(0)],
    )
    print(f"Stopped at {ranker.best_iteration_} / 3000 rounds")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "ranker": ranker,
            "features": list(FEATURES),
            "horizon": HORIZON,
            "horizon_days": HORIZON_DAYS,
            "target_window": TARGET_WINDOW,
            "test_start": str(test_start.date()),
            "best_iteration": int(ranker.best_iteration_),
        },
        MODEL_PATH,
    )
    print(f"Saved model to {MODEL_PATH}")


if __name__ == "__main__":
    main()

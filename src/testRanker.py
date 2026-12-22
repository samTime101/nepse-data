"""Evaluate the LambdaRank model held-out and predict the latest date.

Ported from nepse-ml/test.py (kept there for local experiments). Rows missing
any model feature are dropped before scoring (same complete-feature universe
as training, matching the sibling NEPSE/AIML pipeline), so new listings with
short history cannot pollute the held-out metrics or the latest picks. Beyond
printing, writes models/output/metrics.json and models/output/predictions.csv
(all complete-feature stocks on the latest date, ranked by score) for the
train-model workflow to publish to the model-latest release.
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import ndcg_score

from trainRanker import (
    HORIZON,
    HORIZON_DAYS,
    MODEL_PATH,
    TARGET_WINDOW,
    add_targets,
    load_features,
)

TOP_K = 5
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "models" / "output"


def add_tradable_target(df):
    grouped = df.groupby("symbol", sort=False)["open"]
    entry_open = grouped.shift(-1)
    exit_open = grouped.shift(-(HORIZON_DAYS + 1))
    return pd.concat(
        [df, pd.DataFrame({"o2o_return": exit_open / entry_open - 1}, index=df.index)],
        axis=1,
    )


def evaluate(test, features, ranker):
    test = test.dropna(subset=["target_return", "target_rank_pct"]).copy()
    test["score"] = ranker.predict(test[features])

    daily = []
    o2o_daily = []
    for _, day in test.groupby("published_date"):
        if len(day) < TOP_K:
            continue
        top = day.nlargest(TOP_K, "score")
        bottom = day.nsmallest(TOP_K, "score")
        daily.append(
            {
                "ic": day["score"].corr(day["target_return"], method="spearman"),
                f"ndcg@{TOP_K}": ndcg_score(
                    [day["target_rank_pct"]], [day["score"]], k=TOP_K
                ),
                "top": top["target_return"].mean(),
                "bottom": bottom["target_return"].mean(),
                "market": day["target_return"].mean(),
                "top_win_rate": (top["target_return"] > 0).mean(),
            }
        )
        tradable = day.dropna(subset=["o2o_return"])
        if len(tradable) >= TOP_K:
            o2o_top = tradable.nlargest(TOP_K, "score")
            o2o_bottom = tradable.nsmallest(TOP_K, "score")
            o2o_daily.append(
                {
                    "ic": tradable["score"].corr(
                        tradable["o2o_return"], method="spearman"
                    ),
                    "top": o2o_top["o2o_return"].mean(),
                    "bottom": o2o_bottom["o2o_return"].mean(),
                    "market": tradable["o2o_return"].mean(),
                }
            )
    daily = pd.DataFrame(daily)
    o2o_daily = pd.DataFrame(o2o_daily)

    ic_days = daily["ic"].dropna()
    ic = ic_days.mean()
    ic_std = ic_days.std()
    # IC (Information Coefficient) is a measure of the correlation between predicted and actual returns; higher is better
    # When the model ranks stock A above stock B, is A's actual next-day return above B's return more often than not?
    verdict = "good" if ic >= 0.05 else "weak" if ic >= 0.02 else "bad"
    beat = (daily["top"] > daily["market"]).mean()

    print(
        f"Test: {test['published_date'].min().date()} to {test['published_date'].max().date()} "
        f"({len(daily)} days, {len(test):,} rows)"
    )
    print(f"Horizon:              {HORIZON} ({TARGET_WINDOW})")
    print(f"Mean IC (Spearman):   {ic:+.4f}  ({verdict})")
    print(f"ICIR:                 {ic / ic_std:+.3f}")
    print(f"Days with IC > 0:     {(ic_days > 0).mean():.1%}")
    print(f"Mean NDCG@{TOP_K}:          {daily[f'ndcg@{TOP_K}'].mean():.4f}")
    print(
        f"Top-{TOP_K} daily return:   {daily['top'].mean():+.2%} vs market {daily['market'].mean():+.2%} "
        f"(beat market {beat:.0%} of days)"
    )
    print(
        f"Top-{TOP_K} win rate:       {daily['top_win_rate'].mean():.1%} of picks rose next day"
    )
    print(
        f"Top-{TOP_K} minus bottom-{TOP_K}: "
        f"{(daily['top'].mean() - daily['bottom'].mean()):+.2%}"
    )

    o2o_metrics = {}
    if not o2o_daily.empty:
        o2o_ic_days = o2o_daily["ic"].dropna()
        o2o_ic = o2o_ic_days.mean()
        o2o_top = o2o_daily["top"].mean()
        o2o_bottom = o2o_daily["bottom"].mean()
        o2o_market = o2o_daily["market"].mean()
        print(
            f"Tradable open->open ({len(o2o_daily)} days): "
            f"IC {o2o_ic:+.4f}, top-{TOP_K} {o2o_top:+.2%} vs market {o2o_market:+.2%}, "
            f"top-bottom {(o2o_top - o2o_bottom):+.2%}"
        )
        o2o_metrics = {
            "o2o_days": int(len(o2o_daily)),
            "o2o_ic": float(o2o_ic),
            "o2o_top5_return": float(o2o_top),
            "o2o_bottom5_return": float(o2o_bottom),
            "o2o_market_return": float(o2o_market),
            "o2o_long_short": float(o2o_top - o2o_bottom),
        }
    print()

    result = {
        "test_start": str(test["published_date"].min().date()),
        "test_end": str(test["published_date"].max().date()),
        "test_days": int(len(daily)),
        "test_rows": int(len(test)),
        "ic": float(ic),
        "ic_std": float(ic_std),
        "icir": float(ic / ic_std) if ic_std else None,
        "ic_positive": float((ic_days > 0).mean()),
        "ic_verdict": verdict,
        f"ndcg@{TOP_K}": float(daily[f"ndcg@{TOP_K}"].mean()),
        "top5_return": float(daily["top"].mean()),
        "bottom5_return": float(daily["bottom"].mean()),
        "market_return": float(daily["market"].mean()),
        "excess_return": float(daily["top"].mean() - daily["market"].mean()),
        "long_short": float(daily["top"].mean() - daily["bottom"].mean()),
        "beat_market_rate": float(beat),
        "top5_win_rate": float(daily["top_win_rate"].mean()),
    }
    result.update(o2o_metrics)
    return result


def check(test, features, ranker, date):
    day = test[test["published_date"] == pd.Timestamp(date)].dropna(
        subset=["target_return"]
    ).copy()
    if day.empty:
        raise SystemExit(
            f"No next-day outcome for {date}; try an earlier date or update the data."
        )

    day["score"] = ranker.predict(day[features])
    day["actual_rank"] = day["target_return"].rank(
        ascending=False, method="min"
    ).astype(int)
    top = day.nlargest(TOP_K, "score").copy()
    top["model_rank"] = range(1, len(top) + 1)

    print(f"Model top {TOP_K} vs actual rank for {date} ({len(day)} stocks):")
    print(
        top[["model_rank", "symbol", "score", "actual_rank", "target_return"]].to_string(
            index=False,
            formatters={
                "score": "{:.4f}".format,
                "target_return": "{:+.2%}".format,
            },
        )
    )
    print()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", help="show model vs actual ranking for a past date")
    args = parser.parse_args()

    if not MODEL_PATH.exists():
        raise SystemExit("No saved model found; run `python trainRanker.py` first.")

    artifact = joblib.load(MODEL_PATH)
    ranker = artifact["ranker"]
    features = artifact["features"]

    df = add_tradable_target(add_targets(load_features(extra_columns=("open",))))
    df = df.replace([np.inf, -np.inf], np.nan)
    # Score only rows the model could legally score (same complete-feature
    # universe used in training). Recent listings without 100/200-day history
    # otherwise get scored with NaNs, polluting both the test metrics and the
    # live top-5 with stocks no sibling pipeline would rank.
    df = df.dropna(subset=features).copy()
    test = df[df["published_date"] > pd.Timestamp(artifact["test_start"])].copy()
    if test.empty:
        raise SystemExit("No test data available after the model's test_start date.")

    metrics = evaluate(test, features, ranker)

    if args.date:
        check(test, features, ranker, args.date)

    latest_date = test["published_date"].max()
    latest = test[test["published_date"] == latest_date].copy()
    latest["score"] = ranker.predict(latest[features])
    latest = latest.sort_values("score", ascending=False).reset_index(drop=True)
    latest["rank"] = range(1, len(latest) + 1)

    print(f"Top {TOP_K} stocks for {latest_date.date()} ({HORIZON} horizon):")
    top = latest.nlargest(TOP_K, "score")
    print(
        top[["symbol", "score"]].to_string(
            index=False, formatters={"score": "{:.4f}".format}
        )
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    predictions = latest[
        ["rank", "published_date", "symbol", "score", "close", "target_return"]
    ].copy()
    predictions["published_date"] = predictions["published_date"].dt.date
    predictions_path = OUTPUT_DIR / "predictions.csv"
    predictions.to_csv(predictions_path, index=False)

    metrics.update(
        {
            "horizon": artifact.get("horizon", HORIZON),
            "horizon_days": artifact.get("horizon_days", HORIZON_DAYS),
            "target_window": artifact.get("target_window", TARGET_WINDOW),
            "latest_date": str(latest_date.date()),
            "top5": top["symbol"].tolist(),
            "feature_count": len(features),
            "best_iteration": artifact.get("best_iteration"),
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }
    )
    metrics_path = OUTPUT_DIR / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")

    print(f"\nWrote {predictions_path}")
    print(f"Wrote {metrics_path}")


if __name__ == "__main__":
    main()

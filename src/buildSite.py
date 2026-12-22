#!/usr/bin/env python3
"""Build the GitHub Pages dashboard (docs/index.html) from model outputs.

Reads models/output/metrics.json and models/output/predictions.csv written by
testRanker.py and renders a single self-contained HTML page (no CDN, no JS).
Run it from anywhere:

    python src/buildSite.py

The train-model workflow runs this after publishing the model, so the page
tracks the latest retrain. Publish it with GitHub Pages from the /docs folder.
"""

from __future__ import annotations

import csv
import html
import json
import math
from datetime import datetime
from pathlib import Path
from string import Template

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "models" / "output"
METRICS_PATH = OUTPUT_DIR / "metrics.json"
PREDICTIONS_PATH = OUTPUT_DIR / "predictions.csv"
DATA_DIR = ROOT / "data" / "company-wise"
SITE_PATH = ROOT / "docs" / "index.html"

TOP_K = 5
FEATURE_COUNT = 169
REPO_URL = "https://github.com/samTime101/nepse-data"
RELEASE_URL = f"{REPO_URL}/releases/tag/model-latest"
METRICS_URL = f"{REPO_URL}/releases/download/model-latest/metrics.json"

VERDICTS = {"good", "weak", "bad"}


# --------------------------------------------------------------------------- #
# Formatting helpers
# --------------------------------------------------------------------------- #
def parse_float(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(number) else number


def fmt_date(iso):
    try:
        return datetime.strptime(str(iso), "%Y-%m-%d").strftime("%d %b %Y")
    except (TypeError, ValueError):
        return str(iso)


def fmt_timestamp(iso):
    try:
        moment = datetime.fromisoformat(str(iso).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return str(iso)
    return moment.strftime("%d %b %Y, %H:%M UTC")


def fmt_signed(value, digits=3):
    return "n/a" if value is None else f"{value:+.{digits}f}"


def fmt_pct(value):
    return "n/a" if value is None else f"{value:+.2%}"


def fmt_rate(value):
    return "n/a" if value is None else f"{value:.1%}"


def fmt_int(value):
    return "n/a" if value is None else f"{value:,}"


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #
def load_metrics():
    if not METRICS_PATH.exists():
        raise SystemExit(
            f"{METRICS_PATH} does not exist; run testRanker.py before building the site."
        )
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def lookup_per_change(symbol, date):
    """Percent change vs previous close on `date`, from data/company-wise."""
    if not symbol or not date:
        return None
    path = DATA_DIR / f"{symbol.replace('/', '_')}.csv"
    if not path.exists():
        return None
    found = None
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("published_date") == date:
                found = row.get("per_change")
    return parse_float(found)


def load_predictions(metrics):
    picks = []
    if PREDICTIONS_PATH.exists():
        with PREDICTIONS_PATH.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                try:
                    rank = int(row["rank"])
                except (KeyError, TypeError, ValueError):
                    continue
                if rank > TOP_K:
                    continue
                date = (row.get("published_date") or "").strip()
                symbol = (row.get("symbol") or "").strip()
                picks.append(
                    {
                        "rank": rank,
                        "symbol": symbol,
                        "score": parse_float(row.get("score")),
                        "close": parse_float(row.get("close")),
                        "per_change": lookup_per_change(symbol, date),
                    }
                )
    picks.sort(key=lambda pick: pick["rank"])

    if not picks:
        # Older metrics.json files only carry the symbols.
        latest_date = str(metrics.get("latest_date", ""))
        picks = [
            {
                "rank": index,
                "symbol": symbol,
                "score": None,
                "close": None,
                "per_change": lookup_per_change(symbol, latest_date),
            }
            for index, symbol in enumerate(metrics.get("top5", [])[:TOP_K], start=1)
        ]
    return picks


# --------------------------------------------------------------------------- #
# HTML fragments
# --------------------------------------------------------------------------- #
def render_pick_row(pick):
    symbol = html.escape(pick["symbol"] or "-")
    score = "n/a" if pick["score"] is None else f'{pick["score"]:.3f}'
    close = "n/a" if pick["close"] is None else f'{pick["close"]:,.2f}'
    change = pick.get("per_change")
    change_text = "n/a" if change is None else f"{change:+.2f}%"
    return (
        "        <tr>"
        f'<td class="num col-rank">{pick["rank"]}</td>'
        f"<td>{symbol}</td>"
        f'<td class="num">{score}</td>'
        f'<td class="num">{close}</td>'
        f'<td class="num">{change_text}</td>'
        "</tr>"
    )


def render_picks(picks):
    if not picks:
        return '        <tr><td colspan="5">No predictions available yet.</td></tr>'
    return "\n".join(render_pick_row(pick) for pick in picks)


def render_metric_row(label, value, align="num"):
    cell_class = f' class="{align}"' if align else ""
    return (
        "        <tr>"
        f"<td>{label}</td>"
        f"<td{cell_class}>{value}</td>"
        "</tr>"
    )


def render_stats(metrics):
    ic = parse_float(metrics.get("ic"))
    verdict = str(metrics.get("ic_verdict", ""))
    ic_value = fmt_signed(ic)
    if ic is not None and verdict in VERDICTS:
        ic_value = f"{ic_value} ({verdict})"

    test_start = fmt_date(metrics.get("test_start"))
    test_end = fmt_date(metrics.get("test_end"))
    test_window = (
        f"{test_start} to {test_end} "
        f"({fmt_int(metrics.get('test_days'))} days, "
        f"{fmt_int(metrics.get('test_rows'))} rows)"
    )

    rows = [
        render_metric_row("Mean IC (Spearman)", ic_value),
    ]
    icir = parse_float(metrics.get("icir"))
    if icir is not None:
        rows.append(render_metric_row("ICIR", fmt_signed(icir, 2)))
    ic_positive = parse_float(metrics.get("ic_positive"))
    if ic_positive is not None:
        rows.append(render_metric_row("Days IC > 0", fmt_rate(ic_positive)))
    rows.extend(
        [
            render_metric_row(
                "NDCG@5",
                fmt_signed(parse_float(metrics.get("ndcg@5"))).lstrip("+"),
            ),
            render_metric_row(
                "Top-5 next-day return",
                fmt_pct(parse_float(metrics.get("top5_return"))),
            ),
            render_metric_row(
                "Market next-day return",
                fmt_pct(parse_float(metrics.get("market_return"))),
            ),
        ]
    )
    top_win = parse_float(metrics.get("top5_win_rate"))
    if top_win is not None:
        rows.append(render_metric_row("Top-5 pick win rate", fmt_rate(top_win)))
    rows.append(
        render_metric_row(
            "Days top 5 beat market",
            fmt_rate(parse_float(metrics.get("beat_market_rate"))),
        )
    )
    long_short = parse_float(metrics.get("long_short"))
    if long_short is not None:
        rows.append(render_metric_row("Top 5 minus bottom 5", fmt_pct(long_short)))
    rows.append(
        render_metric_row(
            "Horizon",
            html.escape(format_horizon(metrics)),
            align="",
        )
    )
    rows.append(render_metric_row("Held-out test", test_window, align=""))
    o2o_ic = parse_float(metrics.get("o2o_ic"))
    if o2o_ic is not None:
        o2o_days = metrics.get("o2o_days")
        o2o_label = (
            f"Tradable open-&gt;open IC ({fmt_int(o2o_days)} days)"
            if o2o_days is not None
            else "Tradable open-&gt;open IC"
        )
        rows.append(render_metric_row(o2o_label, fmt_signed(o2o_ic)))
        rows.append(
            render_metric_row(
                "Top-5 open-&gt;open return",
                fmt_pct(parse_float(metrics.get("o2o_top5_return"))),
            )
        )
        rows.append(
            render_metric_row(
                "Market open-&gt;open return",
                fmt_pct(parse_float(metrics.get("o2o_market_return"))),
            )
        )
        rows.append(
            render_metric_row(
                "Top 5 minus bottom 5 (open-&gt;open)",
                fmt_pct(parse_float(metrics.get("o2o_long_short"))),
            )
        )
    return "\n".join(rows)


def format_horizon(metrics):
    horizon = str(metrics.get("horizon") or "1D")
    days = metrics.get("horizon_days")
    if days is None:
        days = 1 if horizon == "1D" else None
    window = str(metrics.get("target_window") or "close(d) -> close(d+1)")
    window_display = window.replace("->", "\u2192")
    if days is not None:
        unit = "trading day" if days == 1 else "trading days"
        return f"{horizon} ({days} {unit}, {window_display})"
    return f"{horizon} ({window_display})"


# --------------------------------------------------------------------------- #
# Page
# --------------------------------------------------------------------------- #
TEMPLATE = Template(
    """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>NEPSE top 5 - LambdaRank model</title>
<meta name="description" content="Top 5 NEPSE stocks predicted for the next trading day, plus held-out accuracy for the 1-day LambdaRank model.">
<style>
  body {
    margin: 0 auto;
    padding: 2rem 1rem 3rem;
    max-width: 720px;
    background: #fff;
    color: #111;
    font: 15px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", Arial, sans-serif;
  }
  h1 { font-size: 1.5rem; margin: 0 0 0.5rem; }
  h2 { font-size: 1.05rem; margin: 2rem 0 0.5rem; }
  p { margin: 0.5rem 0; }
  table { border-collapse: collapse; width: 100%; margin: 0.5rem 0; }
  th, td { border: 1px solid #bbb; padding: 4px 8px; text-align: left; }
  thead th { background: #f0f0f0; }
  .num { text-align: right; font-variant-numeric: tabular-nums; }
  .col-rank { width: 2.5rem; }
  ul { margin: 0.5rem 0; padding-left: 1.25rem; }
  li { margin: 0.2rem 0; }
  .note { color: #555; font-size: 0.85rem; }
  footer {
    margin-top: 2.5rem;
    padding-top: 0.75rem;
    border-top: 1px solid #ccc;
    color: #555;
    font-size: 0.85rem;
  }
  a { color: #0645ad; }
</style>
</head>
<body>
<h1>NEPSE top 5</h1>
<p><strong>Horizon:</strong> $horizon<br>
<strong>Predicted for:</strong> the next trading day after $latest_date<br>
<strong>Data as of:</strong> $latest_date (LambdaRank model)</p>

<h2>Model top 5</h2>
<table>
  <thead>
    <tr><th class="num col-rank" scope="col">#</th><th scope="col">Symbol</th><th class="num" scope="col">Score</th><th class="num" scope="col">Close (NPR)</th><th class="num" scope="col">Change</th></tr>
  </thead>
  <tbody>
$picks
  </tbody>
</table>
<p class="note">Scores rank stocks against each other for the next trading day after $latest_date. Higher is better; they are not probabilities or expected returns. Close and Change are from $latest_date (change is the percent change from the previous close). Stocks missing any model feature (for example recent listings without 100 days of history) are excluded from scoring, as in training.</p>

<h2>Accuracy overview</h2>
<table>
  <tbody>
$stats
  </tbody>
</table>
<p class="note">Measured on the held-out test period, which was not used in training. Only stocks with a complete feature history are scored.</p>
<ul class="note">
  <li>Mean IC: average daily Spearman correlation between model scores and next-day returns (0 means no skill).</li>
  <li>ICIR: mean daily IC divided by its standard deviation; higher means more consistent skill.</li>
  <li>Days IC &gt; 0: share of test days where the model's ranking was positively correlated with next-day returns.</li>
  <li>NDCG@5: how closely the top 5 match the day's best performers (1.0 is a perfect ranking).</li>
  <li>Top-5 next-day return: average next-day return of the five highest-scored stocks.</li>
  <li>Market next-day return: average next-day return of every scored stock in the test window.</li>
  <li>Top-5 pick win rate: average share of the top-5 picks that rose the next day.</li>
  <li>Days top 5 beat market: share of test days the top-5 basket beat the average scored stock.</li>
  <li>Top 5 minus bottom 5: difference between the average next-day return of the five highest- and five lowest-scored stocks.</li>
  <li>Tradable open-&gt;open metrics: scored on open(d+1) to open(d+2), the window reachable if entering at the next session's open. This is lower than close-to-close because it excludes the overnight move from close(d) to open(d+1).</li>
</ul>

<footer>
  <p>LightGBM LambdaRank, $feature_count features, best iteration $best_iteration. Generated $generated_at.</p>
  <p>Historical results do not guarantee future performance. This is not investment advice.</p>
  <p><a href="$repo_url">Repository</a> / <a href="$release_url">Model release</a> / <a href="$metrics_url">metrics.json</a></p>
</footer>
</body>
</html>
"""
)


def build_page():
    metrics = load_metrics()
    picks = load_predictions(metrics)

    values = {
        "horizon": html.escape(format_horizon(metrics)),
        "latest_date": fmt_date(metrics.get("latest_date")),
        "picks": render_picks(picks),
        "stats": render_stats(metrics),
        "feature_count": str(metrics.get("feature_count") or FEATURE_COUNT),
        "best_iteration": fmt_int(metrics.get("best_iteration")),
        "generated_at": fmt_timestamp(metrics.get("generated_at")),
        "repo_url": REPO_URL,
        "release_url": RELEASE_URL,
        "metrics_url": METRICS_URL,
    }
    return TEMPLATE.substitute(values)


def main():
    SITE_PATH.parent.mkdir(parents=True, exist_ok=True)
    SITE_PATH.write_text(build_page(), encoding="utf-8")
    print(f"Wrote {SITE_PATH}")


if __name__ == "__main__":
    main()

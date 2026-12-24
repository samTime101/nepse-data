#!/usr/bin/env python3
"""Build the GitHub Pages dashboard and prediction history pages.

Reads models/output/metrics.json and models/output/predictions.csv written by
testRanker.py, records an immutable daily snapshot into
predictions/history/<as_of>.json (if not already recorded), grades past
snapshots against data/company-wise/, and renders self-contained HTML pages
(no CDN, no JS):

- docs/index.html        latest top-5 picks and held-out model metrics
- docs/predictions.html  committed prediction history vs actual next-day closes

Run it from anywhere:

    python src/buildSite.py

The train-model workflow runs this after publishing the model and commits the
updated dashboard pages and any new prediction snapshot.
"""

from __future__ import annotations

import csv
import html
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from string import Template

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "models" / "output"
METRICS_PATH = OUTPUT_DIR / "metrics.json"
PREDICTIONS_PATH = OUTPUT_DIR / "predictions.csv"
DATA_DIR = ROOT / "data" / "company-wise"
HISTORY_DIR = ROOT / "predictions" / "history"
SITE_PATH = ROOT / "docs" / "index.html"
HISTORY_SITE_PATH = ROOT / "docs" / "predictions.html"

TOP_K = 5
FEATURE_COUNT = 169
RANK_Q80 = 80.0
RANK_Q20 = 20.0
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


def percentile(values, q):
    """Linear-interpolation percentile matching numpy.nanpercentile default."""
    ordered = sorted(v for v in values if v is not None)
    if not ordered:
        return None
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * (q / 100.0)
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def derive_signal(score, q20, q80):
    """Top 20% BUY, bottom 20% SELL, middle 60% HOLD (matches NEPSE verifier)."""
    if score is not None and q20 is not None and q80 is not None:
        if score >= q80:
            return "BUY"
        if score <= q20:
            return "SELL"
    return "HOLD"


def load_full_predictions():
    """Load the full ranked universe from models/output/predictions.csv."""
    rows = []
    if not PREDICTIONS_PATH.exists():
        return rows
    with PREDICTIONS_PATH.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            try:
                rank = int(row["rank"])
            except (KeyError, TypeError, ValueError):
                continue
            symbol = (row.get("symbol") or "").strip().upper()
            if not symbol:
                continue
            rows.append(
                {
                    "rank": rank,
                    "published_date": (row.get("published_date") or "").strip()[:10],
                    "symbol": symbol,
                    "score": parse_float(row.get("score")),
                    "close": parse_float(row.get("close")),
                }
            )
    rows.sort(key=lambda item: item["rank"])
    scores = [item["score"] for item in rows]
    q80 = percentile(scores, RANK_Q80)
    q20 = percentile(scores, RANK_Q20)
    for item in rows:
        item["signal"] = derive_signal(item["score"], q20, q80)
    return rows


def load_predictions(metrics):
    picks = load_full_predictions()[:TOP_K]
    if not picks:
        # Older metrics.json files only carry the symbols.
        picks = [
            {
                "rank": index,
                "symbol": symbol,
                "score": None,
                "close": None,
                "signal": None,
            }
            for index, symbol in enumerate(metrics.get("top5", [])[:TOP_K], start=1)
        ]
    return picks


# --------------------------------------------------------------------------- #
# Prediction history snapshot & grading (mirrors NEPSE/backend/services/verify)
# --------------------------------------------------------------------------- #
def record_snapshot(metrics, full_rows):
    """Persist an immutable daily prediction snapshot if as_of is unseen."""
    as_of = str(metrics.get("latest_date") or "")[:10]
    if not as_of and full_rows:
        as_of = full_rows[0].get("published_date", "")[:10]
    if not as_of or not full_rows:
        return None

    safe_date = "".join(ch for ch in as_of if ch.isdigit() or ch == "-")
    dest = HISTORY_DIR / f"{safe_date}.json"
    if dest.exists():
        return dest

    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    snapshot = {
        "as_of": safe_date,
        "horizon": str(metrics.get("horizon") or "1D"),
        "horizon_days": int(metrics.get("horizon_days") or 1),
        "target_window": str(metrics.get("target_window") or "close(d) -> close(d+1)"),
        "best_iteration": metrics.get("best_iteration"),
        "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "picks": [
            {
                "rank": row["rank"],
                "symbol": row["symbol"],
                "signal": row["signal"],
                "rank_score": None if row["score"] is None else round(row["score"], 4),
                "close": None if row["close"] is None else round(row["close"], 2),
            }
            for row in full_rows
        ],
    }
    dest.write_text(json.dumps(snapshot, separators=(",", ":")) + "\n", encoding="utf-8")
    return dest


def load_snapshots():
    snapshots = []
    if not HISTORY_DIR.exists():
        return snapshots
    for path in sorted(HISTORY_DIR.glob("*.json"), reverse=True):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if data.get("as_of") and isinstance(data.get("picks"), list):
            snapshots.append(data)
    return snapshots


def load_closes(symbols):
    """Load {symbol: {date: close}} only for symbols present in history."""
    closes = {}
    for symbol in sorted(symbols):
        path = DATA_DIR / f"{symbol.replace('/', '_')}.csv"
        if not path.exists():
            continue
        series = {}
        try:
            with path.open(newline="", encoding="utf-8") as handle:
                for row in csv.DictReader(handle):
                    day = str(row.get("published_date") or "")[:10]
                    price = parse_float(row.get("close"))
                    if day and price is not None and price > 0:
                        series[day] = price
        except OSError:
            continue
        if series:
            closes[symbol] = series
    return closes


def grade_snapshots(snapshots):
    """Grade each snapshot's BUY/SELL calls against future closes."""
    symbols = {
        str(pick.get("symbol") or "").upper()
        for snap in snapshots
        for pick in snap.get("picks", [])
        if pick.get("symbol")
    }
    closes = load_closes(symbols)

    boards = []
    total_calls = total_hits = 0
    buy_calls = buy_hits = 0
    sell_calls = sell_hits = 0
    realized_sum = 0.0
    top5_calls = top5_hits = 0
    top5_return_sum = 0.0

    for snap in snapshots:
        as_of = str(snap["as_of"])[:10]
        offset = int(snap.get("horizon_days") or 1)
        raw_picks = sorted(
            snap.get("picks", []),
            key=lambda item: (item.get("rank") is None, item.get("rank") or 999999),
        )
        # Re-derive signals uniformly from stored rank_score.
        scores = [parse_float(item.get("rank_score")) for item in raw_picks]
        q80 = percentile(scores, RANK_Q80)
        q20 = percentile(scores, RANK_Q20)

        rows = []
        board_calls = board_hits = 0
        board_ret_sum = 0.0
        resolves_on = None
        any_resolved = False

        for idx, pick in enumerate(raw_picks, start=1):
            symbol = str(pick.get("symbol") or "").upper()
            rank = int(pick.get("rank") or idx)
            score = parse_float(pick.get("rank_score"))
            signal = derive_signal(score, q20, q80)
            series = closes.get(symbol, {})
            ref_close = parse_float(pick.get("close"))
            if ref_close is None or ref_close <= 0:
                ref_close = series.get(as_of)

            later_dates = sorted(day for day in series if day > as_of)
            fut_date = later_dates[offset - 1] if len(later_dates) >= offset else None
            fut_close = series.get(fut_date) if fut_date else None
            realized = None
            hit = None
            pending = fut_close is None or ref_close is None or ref_close <= 0

            if not pending:
                any_resolved = True
                if resolves_on is None:
                    resolves_on = fut_date
                realized = fut_close / ref_close - 1
                if signal == "BUY":
                    hit = realized > 0
                    board_calls += 1
                    total_calls += 1
                    buy_calls += 1
                    board_ret_sum += realized
                    realized_sum += realized
                    if hit:
                        board_hits += 1
                        total_hits += 1
                        buy_hits += 1
                elif signal == "SELL":
                    hit = realized < 0
                    board_calls += 1
                    total_calls += 1
                    sell_calls += 1
                    board_ret_sum += realized
                    realized_sum += realized
                    if hit:
                        board_hits += 1
                        total_hits += 1
                        sell_hits += 1
            rows.append(
                {
                    "rank": rank,
                    "symbol": symbol,
                    "signal": signal,
                    "score": score,
                    "ref_close": ref_close,
                    "fut_date": fut_date,
                    "fut_close": fut_close,
                    "realized": realized,
                    "hit": hit,
                    "pending": pending,
                }
            )

        status = "resolved" if any_resolved else "pending"
        graded_rows = [r for r in rows if r["signal"] in ("BUY", "SELL")]
        top5_rows = rows[:TOP_K]
        top5_symbols = [r["symbol"] for r in top5_rows]
        top5_resolved = [r for r in top5_rows if r["realized"] is not None]
        board_top5_calls = len(top5_resolved)
        board_top5_hits = sum(1 for r in top5_resolved if r["realized"] > 0)
        board_top5_return_sum = sum(r["realized"] for r in top5_resolved)
        top5_calls += board_top5_calls
        top5_hits += board_top5_hits
        top5_return_sum += board_top5_return_sum
        boards.append(
            {
                "as_of": as_of,
                "horizon": str(snap.get("horizon") or "1D"),
                "target_window": str(snap.get("target_window") or "close(d) -> close(d+1)"),
                "resolves_on": resolves_on,
                "status": status,
                "universe": len(rows),
                "top5": top5_symbols,
                "top5_calls": board_top5_calls,
                "top5_hits": board_top5_hits,
                "top5_hit_rate": (
                    board_top5_hits / board_top5_calls if board_top5_calls else None
                ),
                "top5_avg_return": (
                    board_top5_return_sum / board_top5_calls
                    if board_top5_calls
                    else None
                ),
                "calls": board_calls,
                "hits": board_hits,
                "hit_rate": board_hits / board_calls if board_calls else None,
                "avg_return": board_ret_sum / board_calls if board_calls else None,
                "rows": graded_rows,
                "top5_rows": top5_rows,
            }
        )

    summary = {
        "boards_total": len(boards),
        "boards_resolved": sum(1 for b in boards if b["status"] == "resolved"),
        "boards_pending": sum(1 for b in boards if b["status"] == "pending"),
        "calls": total_calls,
        "hits": total_hits,
        "hit_rate": total_hits / total_calls if total_calls else None,
        "avg_return": realized_sum / total_calls if total_calls else None,
        "buy_calls": buy_calls,
        "buy_hit_rate": buy_hits / buy_calls if buy_calls else None,
        "sell_calls": sell_calls,
        "sell_hit_rate": sell_hits / sell_calls if sell_calls else None,
        "top5_calls": top5_calls,
        "top5_hits": top5_hits,
        "top5_hit_rate": top5_hits / top5_calls if top5_calls else None,
        "top5_win_rate": top5_hits / top5_calls if top5_calls else None,
        "top5_avg_return": top5_return_sum / top5_calls if top5_calls else None,
    }
    return summary, boards


# --------------------------------------------------------------------------- #
# HTML fragments
# --------------------------------------------------------------------------- #
def render_pick_row(pick):
    symbol = html.escape(pick["symbol"] or "-")
    score = "n/a" if pick["score"] is None else f'{pick["score"]:.3f}'
    close = "n/a" if pick["close"] is None else f'{pick["close"]:,.2f}'
    return (
        "        <tr>"
        f'<td class="num col-rank">{pick["rank"]}</td>'
        f"<td>{symbol}</td>"
        f'<td class="num">{score}</td>'
        f'<td class="num">{close}</td>'
        "</tr>"
    )


def render_picks(picks):
    if not picks:
        return '        <tr><td colspan="4">No predictions available yet.</td></tr>'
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
BASE_STYLE = """  body {
    margin: 0 auto;
    padding: 2rem 1rem 3rem;
    max-width: 760px;
    background: #fff;
    color: #111;
    font: 15px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", Arial, sans-serif;
  }
  h1 { font-size: 1.5rem; margin: 0 0 0.5rem; }
  h2 { font-size: 1.05rem; margin: 2rem 0 0.5rem; }
  p { margin: 0.5rem 0; }
  nav { margin: 0 0 1.25rem; font-size: 0.9rem; }
  nav a { margin-right: 1rem; }
  table { border-collapse: collapse; width: 100%; margin: 0.5rem 0; }
  th, td { border: 1px solid #bbb; padding: 4px 8px; text-align: left; }
  thead th { background: #f0f0f0; }
  .num { text-align: right; font-variant-numeric: tabular-nums; }
  .center { text-align: center; }
  .col-rank { width: 2.5rem; }
  .hit { color: #0a6b2e; font-weight: 600; }
  .miss { color: #a11a1a; font-weight: 600; }
  .pending { color: #666; }
  details { margin: 0.75rem 0; border: 1px solid #ccc; padding: 0.4rem 0.75rem; }
  summary { cursor: pointer; font-weight: 600; }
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
  a { color: #0645ad; }"""

TEMPLATE = Template(
    """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>NEPSE top 5 - LambdaRank model</title>
<meta name="description" content="Top 5 NEPSE stocks predicted for the next trading day, plus held-out accuracy for the 1-day LambdaRank model.">
<style>
$style
</style>
</head>
<body>
<nav><strong>Top 5</strong> &middot; <a href="predictions.html">Predictions vs Actual</a></nav>
<h1>NEPSE top 5</h1>
<p><strong>Horizon:</strong> $horizon<br>
<strong>Predicted for:</strong> the next trading day after $latest_date<br>
<strong>Data as of:</strong> $latest_date (LambdaRank model)</p>

<h2>Model top 5</h2>
<table>
  <thead>
    <tr><th class="num col-rank" scope="col">#</th><th scope="col">Symbol</th><th class="num" scope="col">Score</th><th class="num" scope="col">Close (NPR)</th></tr>
  </thead>
  <tbody>
$picks
  </tbody>
</table>
<p class="note">Scores rank stocks against each other for the next trading day after $latest_date. Higher is better; they are not probabilities or expected returns. Close is the reference close from $latest_date (no live intraday or next-day change is shown here — check <a href="predictions.html">Predictions vs Actual</a> once the next trading day closes). Stocks missing any model feature (for example recent listings without 100 days of history) are excluded from scoring, as in training.</p>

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
  <p><a href="predictions.html">Predictions vs Actual</a> / <a href="$repo_url">Repository</a> / <a href="$release_url">Model release</a> / <a href="$metrics_url">metrics.json</a></p>
</footer>
</body>
</html>
"""
)


HISTORY_TEMPLATE = Template(
    """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>NEPSE Predictions vs Actual - History</title>
<meta name="description" content="Daily committed prediction snapshots compared against actual next-trading-day closes on NEPSE.">
<style>
$style
</style>
</head>
<body>
<nav><a href="index.html">Top 5</a> &middot; <strong>Predictions vs Actual</strong></nav>
<h1>Predictions vs Actual</h1>
<p><strong>Horizon:</strong> $horizon<br>
Each daily board is recorded once in <code>predictions/history/</code> and never overwritten, then graded against actual closes from <code>data/company-wise/</code> once the next trading day arrives.</p>

<h2>Scoreboard</h2>
<table>
  <tbody>
$summary_rows
  </tbody>
</table>
<p class="note"><strong>Top-5 hit rate counts only the five highest-ranked picks on each board:</strong> a Top-5 pick is a hit iff its actual next-day return is &gt; 0%. A flat 0.00% move counts as a miss, and open boards stay <em>pending</em> until the resolve session closes. The all-call metrics and detail tables below list every BUY/SELL call for context using the verifier rule: <strong>BUY</strong> = top 20% by model score (HIT iff actual return &gt; 0%); <strong>SELL</strong> = bottom 20% (HIT iff actual return &lt; 0%); <strong>HOLD</strong> (middle 60%) is excluded.</p>

<h2>Recorded boards</h2>
<table>
  <thead>
    <tr><th scope="col">Board Date</th><th scope="col">Predicted For</th><th scope="col">Status</th><th scope="col">Top 5</th><th class="num" scope="col">Top-5 Graded</th><th class="num" scope="col">Top-5 Hit Rate</th><th class="num" scope="col">Top-5 Avg</th></tr>
  </thead>
  <tbody>
$board_rows
  </tbody>
</table>

<h2>Calls by board</h2>
$detail_sections

<footer>
  <p>Generated $generated_at from committed snapshots in <code>predictions/history/</code>.</p>
  <p>Historical results do not guarantee future performance. This is not investment advice.</p>
  <p><a href="index.html">Top 5</a> / <a href="$repo_url">Repository</a> / <a href="$release_url">Model release</a></p>
</footer>
</body>
</html>
"""
)


def render_history_summary(summary):
    top5_hit_rate = summary["top5_hit_rate"]
    rows = [
        render_metric_row("Boards recorded", fmt_int(summary["boards_total"])),
        render_metric_row(
            "Resolved / Pending",
            f'{fmt_int(summary["boards_resolved"])} / {fmt_int(summary["boards_pending"])}',
        ),
        render_metric_row(
            "Top-5 hit rate",
            "pending"
            if top5_hit_rate is None
            else (
                f'{fmt_rate(top5_hit_rate)} '
                f'({fmt_int(summary["top5_hits"])}/{fmt_int(summary["top5_calls"])})'
            ),
        ),
        render_metric_row(
            "Top-5 avg next-day return",
            "pending"
            if summary["top5_avg_return"] is None
            else fmt_pct(summary["top5_avg_return"]),
        ),
        render_metric_row(
            "All-call graded BUY/SELL calls", fmt_int(summary["calls"])
        ),
        render_metric_row(
            "All-call direction hit rate",
            "pending" if summary["hit_rate"] is None else fmt_rate(summary["hit_rate"]),
        ),
        render_metric_row(
            "All-call BUY hit rate",
            "pending"
            if summary["buy_hit_rate"] is None
            else f'{fmt_rate(summary["buy_hit_rate"])} ({fmt_int(summary["buy_calls"])})',
        ),
        render_metric_row(
            "All-call SELL hit rate",
            "pending"
            if summary["sell_hit_rate"] is None
            else f'{fmt_rate(summary["sell_hit_rate"])} ({fmt_int(summary["sell_calls"])})',
        ),
    ]
    return "\n".join(rows)


def render_history_board_rows(boards):
    if not boards:
        return '        <tr><td colspan="7">No prediction boards recorded yet.</td></tr>'
    lines = []
    for board in boards:
        as_of = html.escape(fmt_date(board["as_of"]))
        resolves = (
            html.escape(fmt_date(board["resolves_on"]))
            if board["resolves_on"]
            else '<span class="pending">pending</span>'
        )
        status_cls = "hit" if board["status"] == "resolved" else "pending"
        top5 = html.escape(", ".join(board["top5"]))
        top5_calls = (
            "—"
            if board["top5_hit_rate"] is None
            else fmt_int(board["top5_calls"])
        )
        top5_hit_rate = (
            "—"
            if board["top5_hit_rate"] is None
            else fmt_rate(board["top5_hit_rate"])
        )
        top5_ret = (
            "—"
            if board["top5_avg_return"] is None
            else fmt_pct(board["top5_avg_return"])
        )
        lines.append(
            "        <tr>"
            f"<td>{as_of}</td>"
            f"<td>{resolves}</td>"
            f'<td class="{status_cls}">{board["status"]}</td>'
            f"<td>{top5}</td>"
            f'<td class="num">{top5_calls}</td>'
            f'<td class="num">{top5_hit_rate}</td>'
            f'<td class="num">{top5_ret}</td>'
            "</tr>"
        )
    return "\n".join(lines)


def render_detail_row(row):
    symbol = html.escape(row["symbol"])
    score = "n/a" if row["score"] is None else f'{row["score"]:.4f}'
    ref_close = "n/a" if row["ref_close"] is None else f'{row["ref_close"]:,.2f}'
    if row["pending"]:
        fut_close = "—"
        actual_pct = "—"
        result = '<span class="pending">PENDING</span>'
    else:
        fut_close = f'{row["fut_close"]:,.2f}'
        actual_pct = fmt_pct(row["realized"])
        if row["hit"] is True:
            result = '<span class="hit">HIT</span>'
        elif row["hit"] is False:
            result = '<span class="miss">MISS</span>'
        else:
            result = "—"
    return (
        "        <tr>"
        f'<td class="num col-rank">{row["rank"]}</td>'
        f"<td>{symbol}</td>"
        f'<td class="center">{row["signal"]}</td>'
        f'<td class="num">{score}</td>'
        f'<td class="num">{ref_close}</td>'
        f'<td class="num">{fut_close}</td>'
        f'<td class="num">{actual_pct}</td>'
        f'<td class="center">{result}</td>'
        "</tr>"
    )


def render_detail_sections(boards):
    if not boards:
        return '<p class="note">No prediction snapshots found in <code>predictions/history/</code>.</p>'
    sections = []
    for index, board in enumerate(boards):
        open_attr = " open" if index < 2 else ""
        as_of = html.escape(fmt_date(board["as_of"]))
        resolves = (
            fmt_date(board["resolves_on"]) if board["resolves_on"] else "pending"
        )
        summary_text = (
            f'{as_of} ({html.escape(board["horizon"])}) '
            f'&rarr; {html.escape(resolves)} '
            f'&middot; {len(board["rows"])} BUY/SELL calls'
        )
        if board["top5_hit_rate"] is not None:
            summary_text += (
                f' &middot; Top-5 hit rate {fmt_rate(board["top5_hit_rate"])}'
                f' ({fmt_int(board["top5_hits"])}/{fmt_int(board["top5_calls"])})'
            )
        rows_html = "\n".join(render_detail_row(row) for row in board["rows"])
        sections.append(
            f"<details{open_attr}>\n"
            f"  <summary>{summary_text}</summary>\n"
            "  <table>\n"
            "    <thead>\n"
            '      <tr><th class="num col-rank" scope="col">#</th><th scope="col">Symbol</th><th class="center" scope="col">Call</th><th class="num" scope="col">Score</th><th class="num" scope="col">Ref Close</th><th class="num" scope="col">Actual Close</th><th class="num" scope="col">Actual %</th><th class="center" scope="col">Result</th></tr>\n'
            "    </thead>\n"
            "    <tbody>\n"
            f"{rows_html}\n"
            "    </tbody>\n"
            "  </table>\n"
            "</details>"
        )
    return "\n".join(sections)


def build_page(metrics, picks):
    values = {
        "style": BASE_STYLE,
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


def build_history_page(metrics, summary, boards):
    values = {
        "style": BASE_STYLE,
        "horizon": html.escape(format_horizon(metrics)),
        "summary_rows": render_history_summary(summary),
        "board_rows": render_history_board_rows(boards),
        "detail_sections": render_detail_sections(boards),
        "generated_at": fmt_timestamp(metrics.get("generated_at")),
        "repo_url": REPO_URL,
        "release_url": RELEASE_URL,
    }
    return HISTORY_TEMPLATE.substitute(values)


def main():
    metrics = load_metrics()
    full_rows = load_full_predictions()
    picks = load_predictions(metrics)

    recorded = record_snapshot(metrics, full_rows)
    if recorded is not None:
        print(f"Snapshot ready: {recorded}")

    snapshots = load_snapshots()
    summary, boards = grade_snapshots(snapshots)

    SITE_PATH.parent.mkdir(parents=True, exist_ok=True)
    SITE_PATH.write_text(build_page(metrics, picks), encoding="utf-8")
    print(f"Wrote {SITE_PATH}")

    HISTORY_SITE_PATH.write_text(
        build_history_page(metrics, summary, boards), encoding="utf-8"
    )
    print(f"Wrote {HISTORY_SITE_PATH}")


if __name__ == "__main__":
    main()

# nepse-data

Historical and current daily OHLCV data for companies listed on the Nepal Stock Exchange (NEPSE), stored as one CSV per trading symbol.

> **Fork notice**
>
> This repository is a fork of [Aabishkar2/nepse-data](https://github.com/Aabishkar2/nepse-data), originally created by [Aabishkar2](https://github.com/Aabishkar2) and contributors.
>
> **Forked on:** Tue Oct 6 2026.
>
> The original upstream project is MIT-licensed. The samTime101 fork additions and modifications — fork-specific code, model pipeline, dashboard, workflows, and documentation — are private and proprietary, all rights reserved. No changes or any other use of the fork materials is allowed without the prior written agreement of the author — see [Credits](#credits) and [License](#license).

## What is here

| Path | Contents |
| --- | --- |
| `data/company-wise/` | One CSV per symbol, sorted oldest to newest |
| `cleaned/` | Combined cleaned dataset plus rejected-row reports |
| `src/` | Scrapers, feature builder, and shared helpers |
| `docs/index.html` | GitHub Pages dashboard: latest top 5 + accuracy overview |
| `src/features/` | NEPSE feature definitions, indicators, and sector map |
| `src/constants/companyIdMap.py` | Generated symbol → sharesansar company ID map |
| `.github/workflows/` | Discovery, backfill, daily update, cleaning, feature-build, and stock-map automation |
| `.github/actions/` | Composite actions shared by the workflows |

The dataset currently covers **399 symbols** and contains **over 520,000 daily rows**, with history going back to **1995-07-20**.

## Data

Each file in `data/company-wise/` contains the daily price history for one symbol. For example, [`NMB.csv`](data/company-wise/NMB.csv) contains NMB Bank Limited's data in ascending date order.

A few debenture symbols contain a slash (for example `GBILD84/85`). Since a slash cannot appear in a filename, the slash is stored as an underscore (`GBILD84_85.csv`). The original symbol is preserved in `companyIdMap.py` and in the scrapers.

Each CSV has these columns:

| Column | Description |
| --- | --- |
| `published_date` | Trading date (`YYYY-MM-DD`) |
| `open` | Opening price |
| `high` | Day's high |
| `low` | Day's low |
| `close` | Closing price |
| `per_change` | Percentage change from the previous close (`nan` for the first row of a series) |
| `traded_quantity` | Number of shares traded |
| `traded_amount` | Total turnover for the day |
| `status` | Derived: `1` if close > open, `-1` if open > close, `0` if equal |

Prices and turnover are in Nepalese rupees (NPR).

## Cleaned data

`cleaned/data.csv` is the combined, standardized dataset built from `data/company-wise`. The raw files are only read — cleaning never writes to `data/`. Rejected rows and the OHLC review report are written to `cleaned/rejected/`; OHLC consistency issues are reported but not dropped.

Run it locally from the repo root:

```bash
python src/cleanData.py
```

## Feature data

`src/buildFeatures.py` builds the same 169-feature NEPSE dataset used by
[`nepse-ml`](https://github.com/samTime101/nepse-ml) from the cleaned data:

```bash
python src/buildFeatures.py
```

It reads `cleaned/data.csv` and writes `cleaned/features.csv` (179 columns
including the raw OHLC columns and `symbol`). The feature code and sector map
live in `src/features/`.

`cleaned/features.csv` is about 1.5 GB, which is larger than GitHub's 100 MB
per-file limit, so it is intentionally ignored by Git. The `build-features`
workflow builds it after every successful clean and publishes a gzip copy to
the rolling [`features-latest`](https://github.com/samTime101/nepse-data/releases/tag/features-latest)
release:

```bash
curl -L -o features.csv.gz \
  https://github.com/samTime101/nepse-data/releases/download/features-latest/features.csv.gz
gunzip features.csv.gz
```

## Model (LambdaRank, 1-day)

`src/trainRanker.py` trains a LightGBM LambdaRank model on the 169 features in
`cleaned/features.csv` (next-day return as a per-date percentile relevance
label, 70/15/15 chronological split) and saves `models/lambdarank_1d.pkl`.
`src/testRanker.py` evaluates it held-out (IC, ICIR, NDCG@5, top-5 return and
win rate; rows missing any feature are excluded, as in training), prints the
top 5 for the latest date, and writes `models/output/metrics.json` and
`models/output/predictions.csv`. Run both from `src/`:

```bash
python trainRanker.py
python testRanker.py            # add --date YYYY-MM-DD to check a past date
```

The `train-model` workflow retrains daily right after `build-features`
publishes a new feature dataset, and publishes the model, metrics, and latest
predictions to the rolling
[`model-latest`](https://github.com/samTime101/nepse-data/releases/tag/model-latest)
release (like `features-latest`, the pickle is kept out of git):

```bash
curl -L -O https://github.com/samTime101/nepse-data/releases/download/model-latest/lambdarank_1d.pkl
curl -L -O https://github.com/samTime101/nepse-data/releases/download/model-latest/predictions.csv
curl -L -O https://github.com/samTime101/nepse-data/releases/download/model-latest/metrics.json
```

## Dashboard (GitHub Pages)

[`docs/index.html`](docs/index.html) is a self-contained page (no JS, no
CDN) showing the latest top 5 with their scores and the model's held-out
accuracy overview (IC, ICIR, NDCG@5, top-5 return, pick win rate, beat-market
rate, long/short spread). It is generated from `models/output/metrics.json`
and `models/output/predictions.csv`:

```bash
python src/buildSite.py
```

The `train-model` workflow rebuilds and commits it after every retrain, so the
page stays in sync with `model-latest`. To publish it, enable GitHub Pages
under **Settings → Pages → Build and deployment**: source **Deploy from a
branch**, branch `main`, folder `/docs`. The site is served at
<https://samtime101.github.io/nepse-data/>.

## Running the scrapers locally

The scrapers target Python 3.12, which is what the GitHub Actions workflows use.

```bash
# run everything from src/ — the scripts use paths relative to this directory
cd src

python3.12 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

# refresh the symbol -> company-id map from the live site
# (run this before a backfill so newly listed companies are picked up)
python discoverCompanies.py

# seed history for companies that do not have a CSV yet
# (on a fresh clone this can take a while; existing files are skipped)
python allDataScrapper.py

# append the latest session's prices to existing CSVs
python dailyDataScrapper.py
```

Notes:

- All three scripts must run from `src/`.
- `discoverCompanies.py` regenerates `src/constants/companyIdMap.py`. That file is generated — do not hand-edit it. It merges with the existing map, so delisted companies are never dropped.
- `allDataScrapper.py` skips any symbol that already has a CSV, so re-running it will not clobber or duplicate existing data.
- `dailyDataScrapper.py` only appends to CSVs that already exist and is idempotent — running it twice in a day will not add a duplicate row.
- Network requests use a 30-second timeout.
- The data comes from [sharesansar.com](https://www.sharesansar.com/)'s daily price and company history pages.

## Automation

All scheduled runs are **Monday to Friday**, in Nepal Time (UTC+05:45).

| Workflow | When | Purpose |
| --- | --- | --- |
| `update-stockmap.yml` | 18:30 NPT | Refresh `src/features/stockmap.json` from the live NEPSE company list |
| `discover-companies.yml` | 18:45 NPT | Refresh the symbol map and commit changes to `companyIdMap.py` |
| `backfill-companies.yml` | After discovery finishes, plus a 19:45 NPT retry | Fetch full history for newly discovered symbols |
| `update-daily-data.yml` | 19:15, 20:15, 21:15, 22:15, 23:15 NPT | Append the latest session's prices to existing CSVs |
| `clean-data.yml` | After daily updates and backfills | Build `cleaned/data.csv` and rejected-row reports |
| `build-features.yml` | After cleaning finishes | Build `cleaned/features.csv` and publish `features.csv.gz` to the `features-latest` release |
| `train-model.yml` | After the feature build finishes | Download `features.csv.gz`, retrain the LambdaRank model, evaluate/predict, and publish assets to the `model-latest` release |

`backfill-companies.yml` is connected to `discover-companies.yml` with a `workflow_run` trigger. `build-features.yml` is connected to `clean-data.yml` the same way, and `train-model.yml` is connected to `build-features.yml`. All workflows share the `nepse-data-write` concurrency group so they cannot push over each other, and each commits only when something actually changed.

Each workflow can also be started manually from the **Actions** tab (`workflow_dispatch`). See [`docs/cron-job.org.md`](docs/cron-job.org.md) for optional cron-job.org triggers.

## Credits

- **Original project:** [Aabishkar2/nepse-data](https://github.com/Aabishkar2/nepse-data), created by [Aabishkar2](https://github.com/Aabishkar2) and contributors.
- **Fork maintained at:** [samTime101/nepse-data](https://github.com/samTime101/nepse-data).
- **Forked on:** Tue Oct 6 2026.
- **Data source:** [sharesansar.com](https://www.sharesansar.com/) for daily prices and company history; NEPSE for the underlying market data.

The portions inherited from the original project remain MIT-licensed. The samTime101 fork additions and modifications are private and proprietary, all rights reserved; no changes or other use are allowed without the prior written agreement of the author. Thank you to the original author and everyone who contributed to the upstream dataset.

## Contributing

This fork is not open to external modifications without prior written agreement from the author. Do not submit changes, pull requests, or modifications to the fork-specific materials without contacting samTime101 first in writing. For changes that belong upstream, contribute to [Aabishkar2/nepse-data](https://github.com/Aabishkar2/nepse-data).

## License

- **Upstream portions** (inherited from [Aabishkar2/nepse-data](https://github.com/Aabishkar2/nepse-data)): MIT License — Copyright (c) 2022 Aabishkar2 and contributors.
- **samTime101 fork additions and modifications**: private and proprietary — Copyright (c) 2026 samTime101. All rights reserved. No copying, modification, redistribution, or any other use — and no changes of any kind — is allowed without the prior written agreement of the author.

See [LICENSE](LICENSE) for the full text.

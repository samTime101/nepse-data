# cron-job.org triggers

The workflows already have GitHub `schedule` triggers. cron-job.org is useful
as a backup when GitHub's scheduled runs are delayed, or for running a job on
demand without opening the Actions tab.

All examples below trigger a `workflow_dispatch` with `{"ref":"main"}`.

## 1. Create a GitHub token

Create a **fine-grained personal access token** for `samTime101/nepse-data`:

- Repository access: only `samTime101/nepse-data`
- Repository permissions:
  - **Actions:** Read and write
  - **Metadata:** Read-only
  - **Contents:** Read-only (the workflow itself uses `GITHUB_TOKEN` to push)

A classic token with the `workflow` scope also works.

Keep the token secret. It is sent in the `Authorization` header of every
cron-job.org request.

## 2. Shared request settings

For every job, use:

| Setting | Value |
| --- | --- |
| Request method | `POST` |
| URL | `https://api.github.com/repos/samTime101/nepse-data/actions/workflows/<workflow-file>/dispatches` |
| Request body | `{"ref":"main"}` |
| Expected response | `204 No Content` |

Headers:

```text
Accept: application/vnd.github+json
Authorization: Bearer <GITHUB_PAT>
X-GitHub-Api-Version: 2022-11-28
Content-Type: application/json
```

In cron-job.org, set the job timezone to **Asia/Kathmandu** and use a
**custom cron expression**. Enable failure notifications so a bad token or a
failed dispatch is visible.

## 3. Jobs

| Job title | Workflow file | Cron (Asia/Kathmandu) | UTC equivalent | Purpose |
| --- | --- | --- | --- | --- |
| NEPSE update stock map | `update-stockmap.yml` | `30 18 * * 1-5` | `45 12 * * 1-5` | Refresh `src/features/stockmap.json` before discovery |
| NEPSE discover companies | `discover-companies.yml` | `45 18 * * 1-5` | `0 13 * * 1-5` | Refresh `companyIdMap.py` |
| NEPSE backfill companies | `backfill-companies.yml` | `45 19 * * 1-5` | `0 14 * * 1-5` | Retry full history for new symbols |
| NEPSE update daily data | `update-daily-data.yml` | `15 19,20,21,22,23 * * 1-5` | `30 13,14,15,16,17 * * 1-5` | Append the latest session five times |
| NEPSE clean data | `clean-data.yml` | `45 23 * * 1-5` | `0 18 * * 1-5` | Fallback for the post-update cleaning run |
| NEPSE build features | `build-features.yml` | `15 0 * * 2-6` | `15 18 * * 1-5` | Fallback for the post-clean feature build |
| NEPSE train model | `train-model.yml` | `45 0 * * 2-6` | `0 19 * * 1-5` | Fallback for the post-features retrain + predict |

Only `update-stockmap.yml`, `build-features.yml`, and `train-model.yml` are new. The other rows are
the existing GitHub schedules written in cron-job.org form. If you add all of
them, jobs may run twice; the shared `nepse-data-write` concurrency group
serializes them, but you can remove the GitHub `schedule` blocks if you want
cron-job.org to be the only scheduler.

`build-features.yml` also runs automatically after every successful
`clean-data` run, so its cron-job.org entry is only a fallback. Likewise
`train-model.yml` runs automatically after every successful `build-features`
run, so its cron-job.org entry is only a fallback — and it downloads the
feature dataset from the `features-latest` release, so dispatch it only after
a feature build has published.

## 4. Test one dispatch

Replace `<GITHUB_PAT>` and run:

```bash
curl -i -X POST \
  -H "Accept: application/vnd.github+json" \
  -H "Authorization: Bearer <GITHUB_PAT>" \
  -H "X-GitHub-Api-Version: 2022-11-28" \
  -H "Content-Type: application/json" \
  https://api.github.com/repos/samTime101/nepse-data/actions/workflows/update-stockmap.yml/dispatches \
  -d '{"ref":"main"}'
```

A `204 No Content` response means the workflow was queued. A `404` usually
means the workflow file is not on `main` yet, and `401`/`403` means the token
is missing or does not have Actions write permission.

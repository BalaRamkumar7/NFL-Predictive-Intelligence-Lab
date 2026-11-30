# NFL Predictive Intelligence Lab

Pregame NFL win probabilities built from real nflverse data (2003–2026), tested by a chronological walk-forward backtest against Elo and the betting market, explained factor by factor, and shown in a nine-page dashboard.

**Headline (audited 2026-10-21; 2014 → 2026 wk 6, 3,375 games, pregame data only):** run the way it would actually have been deployed — each season using the model the promotion rule picked from earlier seasons — the system scores log loss **0.6300**. That is **not significantly better than Elo** (0.6328; Δ −0.0028, 95% CI −0.0065 to +0.0010) and clearly worse than the de-vigged betting market (0.6125). The logistic model alone reaches 0.6258 and does beat Elo, but it was chosen with hindsight. Backtests assume the starting QB is known at kickoff; with only last week's starter, log loss is about 0.004 worse (corrected 2026-10-23, see the audit erratum). Full audit: `docs/audit-2026-10-21.md`; methodology: `docs/methodology.md`.

## Quick start

```bash
pip install -r requirements.txt
python scripts/run_pipeline.py            # ingest → clean → features → backtest → trends → predict → quality → duckdb → dashboard (~1 min after first download)
python -m pytest -q                       # 25 tests incl. end-to-end leakage (truncation) and reproducibility
open app/dist/index.html                  # self-contained dashboard (data inlined)
uvicorn backend.api:app --port 8000       # optional JSON API: /predictions?week=7, /predictions/{id}/history, /models/leaderboard, /health
duckdb data/lab.duckdb                    # SQL over every table (views over Parquet)
```

The first run downloads ~460 MB from nflverse GitHub releases. Completed seasons are cached; current-season files refresh on per-source cadences in `configs/sources.toml`.

**In-week refresh** (new injury report / depth chart / results, same model spec): `python scripts/run_pipeline.py --skip-backtest`. A changed feature snapshot or model version appends a new revision to the archive; nothing is overwritten.

**Scheduled refresh:** `python3 scripts/scheduled_refresh.py` (add `--full` after a week ends) runs the pipeline, tests and reproducibility check, writes `reports/refresh_latest.md`, and on success commits and pushes the results to GitHub (`--no-push` to skip). Scheduled tasks run it Thu/Fri/Sun before games and Tuesday after Monday night.

## Layout

| Path | Contents |
|---|---|
| `configs/sources.toml` | Source registry; enable/disable each feed |
| `pipelines/` | `ingest` (retries, backoff, content-addressed raw store, manifest), `clean` (schema checks, franchise ids, de-vig), `teams` (relocations, coordinates), `quality` |
| `features/build.py` | Leak-free pregame features + feature dictionary |
| `models/` | `elo.py`, `zoo.py` (all models), `registry/<version>/` |
| `evaluation/` | `backtest.py` (walk-forward, ablations, selection rule), `metrics.py` |
| `analysis/trends.py` | Hypothesis tests with FDR, persistence and OOS checks |
| `backend/` | `predict.py` (live predictions, intervals, explanations, scenarios, archive), `api.py`, `db.py` |
| `app/` | `template.html` (dashboard), `export.py` → `app/dist/index.html` |
| `data/` | `raw/` (immutable), `clean/`, `features/`, `archive/` (predictions + backtests) |
| `reports/` | Backtest, trends and data-quality JSON |
| `docs/` | Skills audit, data-source audit, methodology, implementation log |

## Status

| Area | State |
|---|---|
| Skills & source audit | Done — `docs/skills-audit.md`, `docs/data-source-audit.md` |
| Historical pipeline (schedules, PBP, injuries, snaps, depth charts) | Done, validated against an independent nflverse table |
| Elo, baselines, logistic, LightGBM, ensemble, market benchmark, blend | Done |
| Walk-forward backtest, calibration, bootstrap CIs, ablations, splits | Done |
| Live predictions with intervals, confidence, explanations, scenarios | Done (week 7 official, week 8 provisional) |
| Append-only prediction archive, feature snapshots, model registry, reproduction check | Done (`python -m backend.reproduce`) |
| Trend discovery (20 hypotheses) | Done |
| Dashboard (9 pages) | Done; static, data inlined |
| Injury model | Partial — snap-weighted injury load (2013+) is built and tested; it did not improve predictions, so only QB availability affects the production model. Weekly reports omit IR players and have no timestamps |
| Weather | Partial — observed weather analysed; no pregame forecast feed reachable from the build sandbox |
| Line movement / multi-book odds | Not integrated (needs The Odds API key or similar) |
| Opponent-adjusted EPA, coaching/scheme features, news extraction | Future |
| Projected score model | Not built — dashboard shows market spread/total instead |
| Continuous automation | Commands + cron guidance provided; nothing runs in the background by itself |

## Limitations to keep in mind
- Market lines in the source have no timestamp; they are treated as near-kickoff lines.
- Historical starting QBs are known only at kickoff, so backtests are kickoff-time forecasts. Early-week live forecasts carry more QB uncertainty than the backtest reflects; QB conflicts between schedule and depth chart are flagged.
- The "estimation range" covers uncertainty from refitting the model only, not outcome or structural uncertainty.
- Explanations are block-level predictive contributions with bootstrap ranges; team-strength components are too collinear to separate.
- Scenario outputs are model simulations, not causal estimates of a player's value.
- No claim of betting profitability is made or supported.

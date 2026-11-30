# Data-source audit & registry

Every row was tested by an actual HTTP request on 2026-10-21. Machine-readable registry: `configs/sources.toml` (on/off switches) and `reports/data_quality.json` (live status, last retrieval, file counts).

## Integrated (real, connected)

| Source | URL pattern | Data | Seasons | Update | Auth / cost | Historical snapshots | Notes |
|---|---|---|---|---|---|---|---|
| nflverse schedules | `nflverse-data/releases/download/schedules/games.csv` | schedule, kickoff, venue, roof/surface, scores, OT, rest days, **listed starting QBs**, coaches, referee, moneyline/spread/total, actual temp & wind | 1999–2026 (incl. future 2026 weeks) | several times daily in season | none, free | **No.** Lines are a single unlabelled snapshot (treated as near-closing); upcoming-game QB is nflverse's projected starter | Validated: Super Bowls XLI and LIX scores match |
| nflverse play-by-play | `pbp/play_by_play_{season}.parquet` | every play with nflfastR EPA, success, WP, CPOE, passer/rusher ids | 1999–2026 (we load 2003+) | nightly | free | n/a (post-game) | 2026 cross-check vs nflverse team box stats: sacks and INTs 100% exact, EPA r = 0.965 |
| nflverse injuries | `injuries/injuries_{season}.csv` | report status (Out/Doubtful/Questionable), practice participation, injury | 2009–2026 | daily in season | free | **Weekly only — no publication timestamps.** Cannot separate Wednesday from Friday designations | Week 7 2026 currently covers 2 teams (Thursday game) |
| nflverse snap counts | `snap_counts/snap_counts_{season}.parquet` | offense/defense/ST snap share per player-game | 2012–2026 | weekly | free | n/a | Joined to injuries via the players crosswalk (pfr_id → gsis_id) |
| nflverse depth charts | `depth_charts/depth_charts_2026.parquet` | timestamped depth charts (field `dt`) | 2026 used | daily | free | Yes (timestamped) | Used for backup-QB scenarios and to flag schedule/depth-chart QB conflicts |
| nflverse team stats | `stats_team/stats_team_week_2026.csv` | team box stats | 2026 used | nightly | free | n/a | Used only for cross-validation |
| nflverse players | `players/players.parquet` | id crosswalk (gsis, pfr, espn…) | all | daily | free | n/a | |

Licence: nflverse-data is distributed for public research use with attribution; the betting lines inside the schedule file originate from third-party books. Verify terms before any commercial use. Raw files are stored content-addressed (`data/raw/<source>/<name>__<sha12>.<ext>`), never overwritten; every attempt is logged in `data/raw/manifest.jsonl`.

## Investigated, not integrated

| Source | Result of test | Would provide | To enable |
|---|---|---|---|
| ESPN public API (`site.api.espn.com`) | 403 from sandbox | live scores, injuries, odds | Undocumented API; check ESPN terms. Run locally |
| NFL.com stats / injury pages | 403 | official injury reports with exact times | Scrape (Bright Data) where terms permit |
| Pro-Football-Reference | 403 | historical cross-checks | Sports-Reference forbids bulk scraping; use nflverse instead |
| Open-Meteo forecast & archive | 403 | **timestamped pregame forecasts**, historical reanalysis | Free, no key. Highest-value next addition when run locally |
| NWS api.weather.gov | 403 | US forecasts | Free, needs User-Agent |
| The Odds API | 403, needs key | multi-book prices, opening→closing movement | Free tier 500 req/month; paid for history |
| Kaggle NFL datasets | 403 | historical spreads (spreadspoke) | Needs Kaggle account |
| Bright Data (all 21 skills) | no key, API 403 | scraping/search for the gaps above | `BRIGHTDATA_API_KEY` + `bdata` CLI |

## Known data limitations that affect modelling

1. **Market lines have no timestamp.** We treat them as near-kickoff lines; the market benchmark therefore represents a kickoff-time prediction, which is also the prediction time used in the backtest.
2. **Starting QB is known only at kickoff historically.** Backtest predictions assume the starter is known (true for kickoff-time forecasts). For upcoming games the listed starter is nflverse's projection; conflicts with the latest depth chart are flagged.
3. **Injury reports are weekly-granular.** The backtest uses the final weekly report as known at kickoff. Early-week predictions show "injury report not yet published" instead of assuming a healthy roster.
4. **Weather is observed, not forecast.** It is excluded from the production model and used only in an "oracle" ablation (which still showed no gain).

# Scheduled refresh — 2026-12-01 20:00 UTC (full, with backtest)

## Pipeline
- exit code 0
- step ingest done in 2.0s: {"ok": 3, "skipped": 58, "failed": 0, "changed": 2, "failures": []}
- step clean done in 26.3s: {"games": 7548, "completed_games": 7455, "seasons": [1999, 2026], "team_game_rows": 12822, "qb_game_rows": 15653, "injury_rows": 74770, "completed_games_missing_pbp": [], "n_missing_pbp": 0, "li
- step features done in 2.9s: {"games": 6504, "seasons": [2003, 2026], "n_features": 195}
- step backtest done in 18.1s: {"production_model": "lr", "reason": "ensemble not significantly better than simpler lr (\u0394 CI includes 0)", "candidates": {"elo": 0.6302031890873807, "elo_lr": 0.6319981690482395, "lr": 
- step trends done in 4.0s: {"n_tests": 20}
- step predict done in 2.5s: {"version": "lr-f7346b38-4ffbfc1f", "official_week": 13, "games": 29, "archived_new": 29, "depth_chart_as_of": "2026-11-30T07:01:16Z"}
- step quality done in 0.2s: {"games": 7548, "completed_games": 7455, "seasons": [1999, 2026], "pbp_seasons": [2003, 2026], "franchises": 32, "dropback_players": 770, "injury_report_players": 5760, "team_game_rows": 12822,
- step duckdb done in 1.9s: ["games", "team_game", "qb_game", "injuries", "game_features", "team_week", "predictions", "backtest"]
- step reproduce done in 0.8s: {"reproduced": 315, "not reproducible: feature snapshot not stored (pre-audit record)": 28}
- step dashboard done in 2.7s: null

## Tests
- 28 passed, 1 warning in 18.63s

## Reproducibility
- {'reproduced': 315, 'not reproducible: feature snapshot not stored (pre-audit record)': 28}

## Data checks
- OK results: latest final kicked off 2026-12-01 01:15 UTC; 0 games >8h past kickoff without a result
- OK injury report week 13: 0/28 teams playing week 13 have a report; first kickoff in 2.2 days (reports are due Wed–Fri)
- OK market lines week 13: 0 week-13 games without a moneyline (snapshot time unknown)
- OK depth charts: latest snapshot 2026-11-30 07:01 UTC (37 h old)

## Newly finished games
- CAR 38, TB 20: model had TB 64% (market 63%) → model wrong
- live record to date: model 53/71, market 51/71; log loss 0.557 vs 0.557

## Prediction changes (upcoming games, newest vs previous revision)
- BUF at NE (wk 13): NE 38% → 29% (-8.8 pts); QB change: Josh Allen/Drake Maye → Josh Allen/Tommy DeVito
- CAR at MIN (wk 13): MIN 73% → 70% (-3.0 pts); confidence Medium → High
- DET at ATL (wk 13): ATL 28% → 28% (-0.0 pts); confidence Medium → High
- GB at NO (wk 13): NO 42% → 33% (-9.2 pts); QB change: Jordan Love/Tyler Shough → Jordan Love/Spencer Rattler
- KC at LA (wk 13): LA 61% → 61% (-0.0 pts); confidence Medium → High
- LAC at TB (wk 13): TB 80% → 79% (-1.1 pts); confidence Medium → Low
- MIA at DEN (wk 13): DEN 88% → 88% (-0.0 pts); confidence Medium → High
- SF at NYG (wk 13): NYG 33% → 33% (+0.0 pts); confidence Medium → High
- WAS at TEN (wk 13): TEN 35% → 35% (+0.0 pts); confidence Medium → High

## Open QB conflicts
- 2026_13_CIN_CLE: schedule lists Shedeur Sanders but CLE depth chart QB1 is Deshaun Watson
- 2026_13_GB_NO: schedule lists Spencer Rattler but NO depth chart QB1 is Tyler Shough
- 2026_13_LAC_TB: schedule lists DJ Uiagalelei but LAC depth chart QB1 is Justin Herbert
- 2026_14_ATL_CLE: schedule lists Shedeur Sanders but CLE depth chart QB1 is Deshaun Watson
- 2026_14_NO_CAR: schedule lists Spencer Rattler but NO depth chart QB1 is Tyler Shough
- 2026_14_LAC_LV: schedule lists DJ Uiagalelei but LAC depth chart QB1 is Justin Herbert

## GitHub
- skipped (--no-push)

**Result: OK**
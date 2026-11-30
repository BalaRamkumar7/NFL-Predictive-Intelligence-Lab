# Scheduled refresh — 2026-11-30 20:10 UTC (full, with backtest)

## Pipeline
- exit code 0
- step ingest done in 61.3s: {"ok": 61, "skipped": 0, "failed": 0, "changed": 61, "failures": []}
- step clean done in 8.1s: {"games": 7548, "completed_games": 7454, "seasons": [1999, 2026], "team_game_rows": 12820, "qb_game_rows": 15651, "injury_rows": 74770, "completed_games_missing_pbp": [], "n_missing_pbp": 0, "lis
- step features done in 3.8s: {"games": 6504, "seasons": [2003, 2026], "n_features": 195}
- step backtest done in 21.4s: {"production_model": "lr", "reason": "ensemble not significantly better than simpler lr (\u0394 CI includes 0)", "candidates": {"elo": 0.6301254071018669, "elo_lr": 0.6319334865610897, "lr": 
- step trends done in 5.2s: {"n_tests": 20}
- step predict done in 3.4s: {"version": "lr-f7346b38-cb37d007", "official_week": 12, "games": 15, "archived_new": 15, "depth_chart_as_of": "2026-11-30T07:01:16Z"}
- step quality done in 0.2s: {"games": 7548, "completed_games": 7454, "seasons": [1999, 2026], "pbp_seasons": [2003, 2026], "franchises": 32, "dropback_players": 770, "injury_report_players": 5760, "team_game_rows": 12820,
- step duckdb done in 0.0s: ["games", "team_game", "qb_game", "injuries", "game_features", "team_week", "predictions", "backtest"]
- step reproduce done in 1.0s: {"reproduced": 286, "not reproducible: feature snapshot not stored (pre-audit record)": 28}
- step dashboard done in 2.8s: null

## Tests
- 28 passed, 1 warning in 20.71s

## Reproducibility
- {'reproduced': 286, 'not reproducible: feature snapshot not stored (pre-audit record)': 28}

## Data checks
- OK results: latest final kicked off 2026-11-30 01:20 UTC; 0 games >8h past kickoff without a result
- OK injury report week 12: 2/2 teams playing week 12 have a report; first kickoff in 0.2 days (reports are due Wed–Fri)
- OK market lines week 12: 0 week-12 games without a moneyline (snapshot time unknown)
- OK depth charts: latest snapshot 2026-11-30 07:01 UTC (13 h old)

## Newly finished games
- NE 24, CHI 30: model had CHI 57% (market 58%) → model right
- PIT 16, NO 10: model had NO 36% (market 39%) → model right
- CIN 35, BAL 13: model had BAL 44% (market 51%) → model right
- CLE 27, TEN 24: model had TEN 44% (market 46%) → model right
- IND 10, MIN 16: model had MIN 75% (market 71%) → model right
- MIA 28, NYJ 25: model had NYJ 56% (market 66%) → model wrong
- NYG 27, HOU 21: model had HOU 77% (market 80%) → model wrong
- SF 20, ATL 29: model had ATL 33% (market 43%) → model wrong
- TB 43, CAR 13: model had CAR 67% (market 59%) → model wrong
- DEN 30, ARI 16: model had ARI 38% (market 32%) → model right
- GB 17, DET 20: model had DET 66% (market 61%) → model right
- LA 35, LV 21: model had LV 36% (market 37%) → model right
- KC 3, SEA 20: model had SEA 53% (market 56%) → model right
- DAL 38, PHI 21: model had PHI 50% (market 34%) → model right
- CAR 19, GB 27: model had GB 73% (market 62%) → model right
- ARI 33, DAL 30: model had DAL 76% (market 75%) → model wrong
- ATL 0, TB 16: model had TB 60% (market 55%) → model right
- BAL 10, BUF 36: model had BUF 78% (market 61%) → model right
- CLE 6, PIT 27: model had PIT 65% (market 62%) → model right
- IND 7, JAX 42: model had JAX 77% (market 80%) → model right
- LV 38, NYJ 33: model had NYJ 56% (market 53%) → model wrong
- MIN 15, DET 19: model had DET 55% (market 60%) → model right
- TEN 36, CIN 43: model had CIN 86% (market 80%) → model right
- LAC 9, LA 24: model had LA 76% (market 72%) → model right
- KC 24, DEN 28: model had DEN 52% (market 48%) → model right
- NE 24, MIA 19: model had MIA 29% (market 27%) → model right
- PHI 10, WAS 27: model had WAS 61% (market 68%) → model right
- CHI 34, SEA 17: model had SEA 62% (market 60%) → model wrong
- JAX 33, BAL 10: model had BAL 28% (market 20%) → model right
- CIN 34, ATL 17: model had ATL 29% (market 38%) → model right
- CLE 22, NO 23: model had NO 72% (market 60%) → model right
- DAL 27, IND 23: model had IND 42% (market 33%) → model right
- DEN 26, CAR 21: model had CAR 37% (market 44%) → model right
- DET 19, MIA 9: model had MIA 29% (market 28%) → model right
- LA 20, WAS 13: model had WAS 38% (market 32%) → model right
- NYG 19, PHI 11: model had PHI 41% (market 41%) → model right
- NYJ 12, KC 35: model had KC 80% (market 81%) → model right
- HOU 44, LAC 22: model had LAC 32% (market 32%) → model right
- ARI 3, SEA 17: model had SEA 75% (market 78%) → model right
- GB 45, NE 27: model had NE 63% (market 60%) → model wrong
- LV 17, SF 38: model had SF 83% (market 79%) → model right
- TB 24, CHI 27: model had CHI 69% (market 70%) → model right
- BUF 23, MIN 6: model had MIN 45% (market 40%) → model right
- WAS 24, NYG 21: model had NYG 56% (market 54%) → model wrong
- NE 10, DET 35: model had DET 52% (market 57%) → model right
- BUF 31, NYJ 12: model had NYJ 22% (market 20%) → model right
- CAR 20, NO 17: model had NO 57% (market 53%) → model wrong
- HOU 24, CLE 27: model had CLE 38% (market 34%) → model wrong
- JAX 40, TEN 23: model had TEN 23% (market 18%) → model right
- KC 35, ATL 13: model had ATL 35% (market 38%) → model right
- MIA 22, IND 24: model had IND 65% (market 56%) → model right
- MIN 30, GB 10: model had GB 64% (market 67%) → model wrong
- LA 34, ARI 6: model had ARI 25% (market 21%) → model right
- SEA 21, LV 13: model had LV 27% (market 34%) → model right
- SF 46, DAL 40: model had DAL 41% (market 36%) → model right
- PIT 18, CIN 38: model had CIN 59% (market 62%) → model right
- LAC 23, BAL 20: model had BAL 64% (market 66%) → model wrong
- IND 3, HOU 26: model had HOU 75% (market 81%) → model right
- ARI 7, KC 34: model had KC 83% (market 88%) → model right
- BAL 33, CAR 35: model had CAR 58% (market 55%) → model right
- MIA 9, BUF 26: model had BUF 87% (market 89%) → model right
- NO 13, CHI 21: model had CHI 81% (market 80%) → model right
- PIT 16, PHI 19: model had PHI 37% (market 35%) → model wrong
- TB 21, DET 31: model had DET 61% (market 63%) → model right
- TEN 30, DAL 51: model had DAL 80% (market 80%) → model right
- NYJ 27, LAC 24: model had LAC 54% (market 52%) → model wrong
- JAX 18, NYG 23: model had NYG 33% (market 32%) → model wrong
- LV 24, DEN 38: model had DEN 84% (market 74%) → model right
- MIN 10, SF 35: model had SF 64% (market 76%) → model right
- CIN 20, WAS 22: model had WAS 36% (market 35%) → model wrong
- live record to date: model 53/70, market 51/70; log loss 0.551 vs 0.551

## Prediction changes (upcoming games, newest vs previous revision)
- no upcoming prediction moved by 1 point or more

## Open QB conflicts
- 2026_13_CIN_CLE: schedule lists Shedeur Sanders but CLE depth chart QB1 is Deshaun Watson
- 2026_13_LAC_TB: schedule lists DJ Uiagalelei but LAC depth chart QB1 is Justin Herbert
- 2026_13_BUF_NE: schedule lists Drake Maye but NE depth chart QB1 is Tommy DeVito

## GitHub
- skipped (--no-push)

**Result: OK**
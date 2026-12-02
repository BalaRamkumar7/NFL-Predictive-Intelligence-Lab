# Implementation log

**2026-10-21**
- Audited environment: 21 Bright Data skills present but unusable (no key/CLI, API blocked). Only GitHub/PyPI egress allowed; nflverse release files reachable.
- Ingested 61 nflverse files (~460 MB), all succeeded. Raw store content-addressed with manifest.
- Clean step: schema checks, franchise mapping (OAK→LV, SD→LAC, STL→LA), de-vigged market probabilities, PBP → team-game and QB-game aggregates, injuries joined to prior-four-game snap share. 0 completed games missing PBP since 2003.
- Validation: Super Bowl XLI/LIX scores correct; 2026 sacks/INTs match nflverse team stats exactly (186 team-games), EPA r=0.965.
- Injury features: distinguished "no report published yet" (NaN) from "reported, nobody listed" (0) after noticing week 7 has reports for only two teams.
- QB ratings: replaced a lookup that fell back to a QB's latest (future) rating with a timestamp-searched timeline.
- Backtest: logistic beats Elo; ensemble not significantly better than logistic → logistic promoted; market best; injury feature no help; QB group most valuable.
- Trends: 20 hypotheses; none beats the market after FDR; QB and rest beat Elo.
- Tests caught a leak: the first PBP season's priors used that same season's league averages. Fixed with a fixed generic prior; 2003 is warm-up only, so backtest metrics were unchanged.
- Model version string changed to a code+data hash (stable across reruns); prediction archive re-initialised once before the first official run so it holds only production-format records.
- Dashboard rendered headlessly at 1280px and 400px: no JS errors, no horizontal overflow.

**2026-10-21 — independent audit** (details: `docs/audit-2026-10-21.md`)
- Reproduced all metrics exactly. Feature leakage: none (truncation test, 6 cutoffs). Team ids, rolling stats and calibration sound.
- Fixed: hindsight selection in headline (as-deployed record added: 0.6300, not significantly better than Elo); selection-rule bug; 108 wrong listed QBs (PBP first-snap starter); 2012 injury zeros; within-season snap lookback; non-reproducible predictions (snapshots + data-hashed versions); unstable explanations (blocks + bootstrap ranges); unvalidated confidence tiers; download-time freshness; tautological tests; ties, Arizona DST, rolling windows.
- Measured: early-week information set costs +0.0067 log loss.
- Archive: revision 1 (pre-audit, 28 rows) retained and marked non-reproducible; revision 2 (post-audit) reproduces exactly.

**2026-10-23 — in-week refresh after Thursday Night Football**
- `run_pipeline.py --skip-backtest`: 6 current-season files updated, 0 failures. NE 24 at CHI 30 recorded; first live prediction settled (CHI 57% pregame, correct; log loss 0.563 vs market 0.540).
- All 26 teams still to play Week 7 now have injury reports. QB conflicts in Week 7 fell from 5 to 3 (SEA now lists Sam Darnold: KC at SEA moved from 49% to 56% SEA; NYG at HOU confidence up to High).
- New model version `lr-6c58871e-ece87086` (same spec, one more game of training data); 27 new revisions archived; 55/55 post-audit predictions reproduce.
- Dashboard: finished games now leave the upcoming list and appear under "Final" with the last pre-kickoff prediction; Track record shows a live scorecard. Test updated accordingly (25 passing).

**2026-10-23 — regularisation fix** (details: erratum in `docs/audit-2026-10-21.md`)
- `LR.fit` now honours a single-value C grid and refits on train+validation whenever a validation season is given. Production model C = 0.003 (registry metadata and fitted model agree).
- Full rerun: leaderboard unchanged; ablations corrected (QB +0.0058 still significant; Elo no longer; early-week penalty +0.0044, was +0.0067). Live probabilities moved ≤ 4.3 pts, no pick flipped. Version `lr-f7346b38-ece87086`, 27 new revisions.
- 27 tests passing (2 added).

**2026-10-28 — Week 7 complete, full refresh**
- Full pipeline run (with backtest): 7 files updated, 0 failures, 13 new results. Backtest now 3,389 common games; as deployed 0.6302, logistic 0.6260, Elo 0.6331, market 0.6127; selection unchanged (logistic, C = 0.003).
- Live Week 7 scorecard (last pre-kickoff prediction): model 10/14, market 9/14; log loss 0.688 vs market 0.680.
- QB conflicts in Week 7: depth chart was right in 2 of 3 (TB: Mayfield started, schedule listed Daniels; PHI: McKee started, schedule listed Hurts; BAL: Huntley started as listed).
- Correction to chat reports of 2026-10-23: the "Bears at Seahawks" figures quoted (61%, then 58%) were Seattle's chances, not Chicago's.
- New version `lr-f7346b38-a33d2092`; Week 8 official (14 games), Week 9 provisional (15). 111 post-audit predictions reproduce. 27 tests pass.

**2026-11-03 — Week 8 complete, full refresh**
- Full pipeline run (with backtest): 7 files updated, 0 failures, 14 new results. Backtest 3,403 common games; as deployed 0.6298, logistic 0.6256, Elo 0.6327, market 0.6124; as deployed vs Elo Δ −0.0030 [−0.0067, +0.0005] (still not significant). Selection unchanged (logistic, C = 0.003).
- Live Week 8 scorecard: model 11/14, market 10/14; log loss 0.538 vs market 0.558. Scored predictions were revision 5 (Wed 28 Oct): no refresh ran before kickoff, so Friday injury reports were not used.
- Live to date (28 games, Weeks 7–8): model 21, market 19; log loss 0.613 vs 0.619. Too few games to judge.
- Week 8 QB conflicts both resolved as the schedule listed (Jackson for BAL, McKee for PHI). BAL depth chart now lists Huntley QB1, Jackson 4th; Week 9 JAX at BAL model 34% vs market 20%.
- New version `lr-f7346b38-ad6798e9`; Week 9 official (15 games), Week 10 provisional (14). 140 post-audit predictions reproduce. 27 tests pass.

**2026-11-03 — automatic refresh set up**
- New `scripts/scheduled_refresh.py`: runs the pipeline (`--full` adds backtest + trends), the tests and the reproducibility check, then writes `reports/refresh_latest.md` (newly finished games scored, prediction moves ≥1 pt, QB/confidence changes, open QB conflicts, data checks). Non-zero exit on any failure; failed runs are not published.
- Scheduled tasks deliver into this session (where the project lives): test run 3 Nov 5:29 PM ET; Week 9 refreshes Thu 5 Nov 5 PM ET (before TNF), Fri 6 Nov 5 PM ET, Sun 8 Nov 8:30 AM ET (before the 9:30 AM game), Tue 10 Nov 3 PM ET (full; schedules the next week's four runs, through Week 18).

**2026-11-03 — GitHub**
- Project pushed to the private repo BalaRamkumar7/NFL-Predictive-Intelligence-Lab (`main`). Raw/clean data excluded by `.gitignore`; the pipeline re-downloads it.
- `scheduled_refresh.py` now commits and pushes after every successful refresh (predictions, feature snapshots, models, reports, dashboard). Failed refreshes are never committed; a failed push leaves the commit local and the next run pushes it. `--no-push` skips this.
- Project folder moved to `/home/claude/nfl-predictive-intelligence-lab`; `/home/claude/nfl-lab` is a symlink so existing paths keep working.

**2026-11-05 — Thursday refresh, Week 9 (scheduled)**
- 6 files updated, 0 failures; 29 new revisions; 169 post-audit predictions reproduce; 27 tests pass. Run with `--no-push` while the GitHub setup is being decided (results committed with the next pushed refresh).
- BAL: Lamar Jackson and Tyler Huntley both Out; Joe Fagnano starts tonight. JAX at BAL now BAL 28% (was 34% with Huntley); market 20%. New Week 9 QB conflicts: CLE (Sanders listed, Watson QB1), SEA (Lock listed, Darnold QB1).
- Report script: provisional games whose starters were not yet listed now read "starters now listed" instead of "nan".

**2026-11-06 — catch-up refresh after Thursday Night Football**
- Thursday's dashboard publish was refused because it used the `nfl-lab` symlink path; re-ran `scheduled_refresh.py --no-push` Friday afternoon (OK) and published from the real folder. Remaining Week 9 scheduled tasks now use `/home/claude/nfl-predictive-intelligence-lab` and `--no-push`.
- TNF: JAX 33, BAL 10 (Fagnano started). Model had BAL 28%, market 20%: model right. Live to date (29 games): model 22, market 20; log loss 0.604 vs 0.605.
- Week 9 injury reports 28/28. Open QB conflicts: CLE at NO (Sanders listed, Watson QB1), ARI at SEA (Lock listed, Darnold QB1), wk 10 LAC at BAL (Huntley listed, Fagnano QB1). 197 post-audit predictions reproduce; 27 tests pass.

**2026-11-06 — Friday refresh, Week 9 (scheduled, 5 PM ET)**
- 1 file updated, 0 failures; no new revisions (no Week 9 feature changed since the afternoon run), so no prediction moved and no confidence changed. Injury reports 28/28; depth charts as of 5 Nov 15:23 UTC.
- The same three QB conflicts remain open (CLE, SEA, wk 10 BAL). Run with `--no-push`.

**2026-11-08 — Sunday morning refresh, Week 9 (scheduled, 8:30 AM ET)**
- 6 files updated, 0 failures; 20 new revisions (depth charts as of 8 Nov 07:01 UTC), none moved by 1 point or more and no confidence changed. 217 post-audit predictions reproduce; 27 tests pass.
- QB conflicts unchanged (CLE Sanders/Watson, SEA Lock/Darnold, wk 10 BAL Huntley/Fagnano). GitHub push still failing (repository not found); results committed locally.

**2026-11-10 — Week 9 complete, full refresh**
- Full pipeline run (with backtest): 6 files updated, 0 failures, 14 new results. Live Week 9 scorecard (last pre-kickoff prediction, 15 games): model 14/15, market 14/15; log loss 0.427 vs market 0.420. Only miss: GB at NE (NE 63%, market 60%; GB won 45–27).
- Live to date (43 games, Weeks 7–9): model 35, market 33; log loss 0.549 vs 0.550.
- Fix: the PBP "first dropback" starter rule credited Derrick Henry (RB, one trick-play pass) as BAL's Week 9 starter. Non-QBs with fewer than 3 dropbacks in a game are now skipped (Taysom Hill, Kendall Hinton still count). 14 historical team-games corrected (e.g. Cribbs → Geno Smith 2013, McAfee → Luck 2014, Beckham → Mayfield 2019). Test added (28 pass). Backtest after fix, 3,418 games: as deployed 0.6295 (0.6289 before fix), logistic 0.6248, Elo 0.6321, market 0.6116; as deployed vs Elo Δ −0.0026 [−0.0062, +0.0007], still not significant. No live prediction moved by 1 point. Selection unchanged (logistic, C = 0.003).
- Data issue, not corrected: the schedule feed lists Kirk Cousins (LV, same player id) as MIN's Week 10 and 11 QB; MIN's depth chart has Kyler Murray, and Carson Wentz started Week 9. This moved MIN at GB from GB 54% to 64%. BAL depth chart now lists Jacoby Brissett (acquired 4 Nov) QB1.
- New version `lr-f7346b38-92a39be9`; Week 10 official (14 games), Week 11 provisional (13). 271 post-audit predictions reproduce.

**2026-11-12 to 2026-11-20 — refreshes lost in a workspace reset (summary from the chat record)**
- In-week refreshes ran on Nov 12, 13, 15, 17, 18, 19 and 20, but their outputs were lost when the cloud workspace was reset around Nov 21. The project was restored on Nov 30 from Bala's Nov 10 copy, so predictions archived after Nov 10 are gone.
- Points recorded at the time: the Kirk Cousins listing for MIN was correct (LV traded him back to MIN at the deadline). In Week 10 the depth chart was right in all three QB conflicts (BAL Brissett, ARI Beck, MIA McCord). Commits carry no co-author lines and credit Bala only.

**2026-11-30 — restored from the Nov 10 copy, full refresh (Week 12 nearly complete)**
- All 61 source files re-downloaded, 0 failures; 28 tests pass; 286 post-audit predictions reproduce.
- Live scorecards use the last prediction archived before kickoff, which for Weeks 10 and 11 is now the Nov 10 revision (Week 11 was still provisional then). Week 10: model 9/14, market 9/14, log loss 0.598 vs 0.601. Week 11: model 9/13, market 9/13, log loss 0.508 vs 0.500. Live to date (70 games, Weeks 7–11): model 53, market 51; log loss 0.551 vs 0.551.
- Week 12 (Thanksgiving through Sunday, 15 games) has no archived pregame predictions, so it is not in the live record. Reconstructed by the walk-forward backtest (pregame data, actual starters): logistic 11/15, log loss 0.618; market 11/15, 0.596; Elo 10/15, 0.560. Not a live result.
- nflverse re-released its play-by-play data: EPA inputs for past games changed (Elo and market numbers, which use only scores and lines, are identical). The backtest moved accordingly, 3,460 games: as deployed 0.6273, logistic 0.6242, Elo 0.6313, market 0.6109. As deployed vs Elo Δ −0.0040 [−0.0079, −0.0002], now just significant because the earlier-season picks for 2021–22 switched from Elo to logistic. Treat as fragile.
- Observed: `dome` for retractable-roof games is filled in only after the game (KC at ATL, MIA at IND, SF at DAL showed 0 before, 1 after). Historical rows therefore use post-game roof status, a small hindsight effect in the backtest to check.
- New version `lr-f7346b38-cb37d007`; Week 12 Monday game official, Week 13 provisional (14). QB conflicts: CLE (Sanders listed, Watson QB1), LAC (Uiagalelei listed, Herbert QB1), NE (Maye listed, DeVito QB1).

**2026-12-01 — Week 12 complete, full refresh**
- MNF: CAR 38, TB 20. Model had TB 64% (market 63%): both wrong. Live to date (71 games): model 53, market 51; log loss 0.557 vs 0.557.
- Backtest 3,461 games: as deployed 0.6274, logistic 0.6243, Elo 0.6314, market 0.6110; as deployed vs Elo Δ −0.0040 [−0.0079, −0.0001]. Selection unchanged (logistic, C = 0.003).
- Week 13 official (14 games), Week 14 provisional. Schedule now lists DeVito for NE (BUF at NE: NE 38% → 29%) and Rattler for NO (GB at NO: NO 42% → 33%). Open QB conflicts: CLE (Sanders listed, Watson QB1), NO (Rattler listed, Shough QB1), LAC (Uiagalelei listed, Herbert QB1). Version `lr-f7346b38-4ffbfc1f`; 315 post-audit predictions reproduce; 28 tests pass.

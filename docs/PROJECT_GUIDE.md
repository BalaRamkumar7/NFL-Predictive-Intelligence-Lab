# NFL Predictive Intelligence Lab — Plain-English Project Guide

*Written 21 October 2026, after inspecting the project files, data, logs, stored predictions and evaluation reports. Every number below was read from the project's own outputs unless it is labelled **HYPOTHETICAL** or **ESTIMATE**. Nothing in the project was changed while writing this guide.*

How to read this guide:
- **Fact** = read directly from the project's files or test runs.
- **HYPOTHETICAL** = an invented example to teach a concept. It is not a real prediction.
- **Not verified** = something I could not confirm, with instructions for checking it.

---

## Part 1 — Executive summary

### What was built
A system that estimates the chance each NFL team wins an upcoming game, using real historical NFL data from 2003 to the present. It has three parts:
1. **A data pipeline.** This is a chain of programs that downloads NFL data, checks it and organizes it.
2. **Several prediction models.** These learn from past games and turn current information into win probabilities.
3. **A dashboard.** This is a web page with nine screens showing the predictions, the reasons behind them, how accurate the system has been, and the health of the data.

### What it can do right now (facts)
- Produce win probabilities from real data for every game in **Week 7 of the 2026 season** (14 games, labelled "official") and **Week 8** (14 games, labelled "provisional").
- Show, for each game, which factors pushed the prediction one way or the other, how much the different models disagree, and how the betting market sees the same game.
- Show how the system would have performed on **3,375 past games (2014 to Week 6 of 2026)**, each predicted using only information available before kickoff.
- Store every prediction permanently, so it can be checked later. The 28 newest predictions can be recreated exactly from saved inputs.
- Run **25 automated tests**. All 25 passed when this guide was written.

### What it cannot do yet
- **It does not update itself.** The data was downloaded once, on 21 Oct 2026 at about 7:18 PM Eastern. Injury news or quarterback announcements after that are not included until someone re-runs the pipeline.
- **It does not beat the betting market.** On past games, the market's probabilities were clearly more accurate.
- **It does not predict scores.** It only predicts who wins. Where a score-style number appears (the point spread and total), it comes from the betting market, not the model.
- **It does not use weather forecasts, timestamped injury reports, injured-reserve lists, or line movement over time.** None of these sources was reachable or available.
- **It is not hosted as a live website.** The dashboard is a saved snapshot of one moment.

### Is it a working application?
**Yes: it is a working prototype, not a plan.** It runs from start to finish on real data, produces real predictions, and has been tested and audited. It is a prototype because:
- it must be refreshed by hand,
- it has no track record yet on games that hadn't happened when it predicted them (its first live games are this Thursday),
- and its accuracy is roughly equal to a simple rating system, not better than it.

### Does it make predictions from real NFL data?
**Yes.** All predictions use real data from **nflverse**, a widely used free public NFL data project. No placeholder or made-up numbers feed any prediction or chart. The project does contain a few hand-set constants, such as stadium map coordinates and some "starting assumption" values; these are listed in Part 3.

### How to access it
- **Dashboard:** https://claude.ai/artifact/NeKDWb7X4bWy9pwRmHC44b. It is private to you until you share it. A copy is also inside the project at `app/dist/index.html`, which opens in any web browser.
- **Project files:** the zip file `nfl-predictive-intelligence-lab.zip` delivered in our conversation. To re-run anything you'll need Python on a computer (Part 10), or you can ask me to run it here.

### The three most important things to understand
1. **A probability is not a promise.** "65%" means the team loses about 1 time in 3 in situations like this one. A good model is still wrong about a third of the time.
2. **This model is a second opinion, not an edge.** Tested honestly, it is about as good as a well-known rating system (Elo) and clearly worse than the betting market. When it disagrees strongly with the market, the market is usually the one with better information, often about a quarterback or an injury.
3. **Its predictions are only as current as its last refresh.** Five of this week's 14 games carry a warning that the expected starting quarterback is uncertain. Quarterback is the biggest single factor the model uses.

---

## Part 2 — What was actually built

### The journey from raw data to a prediction

```
1. DOWNLOAD     nflverse files (schedules, every play since 2003, injuries, snap counts, depth charts)
                  → stored untouched in data/raw/, every download logged
2. CLEAN        check the files make sense, fix team-name changes (Oakland → Las Vegas, etc.),
                  replace wrong "listed starting QB" entries with the QB who actually took the first snap
                  → data/clean/
3. FEATURES     turn history into pregame numbers for each game: team ratings, QB rating, rest days,
                  travel, etc., using only games that had already happened
                  → data/features/
4. BACKTEST     pretend to be in each past season, train on earlier seasons, predict that season,
                  score the predictions → reports/backtest_latest.json
5. TRENDS       test 20 popular "betting angle" ideas → reports/trends.json
6. PREDICT      train the chosen model on all completed games, predict upcoming games,
                  save every prediction and its inputs permanently → data/archive/
7. CHECK        data-quality report, reproducibility check → reports/
8. DASHBOARD    bundle everything into one web page → app/dist/index.html
```

One command runs all eight steps: `python3 scripts/run_pipeline.py` (Part 10).

### Components

| Component | What it does, in ordinary language | Why it matters | Status | Where to find it |
|---|---|---|---|---|
| Source list | Lists every data source, whether it's switched on, and why disabled ones are off | Controls where data comes from | Implemented; used on every run | `configs/sources.toml` |
| Downloader | Fetches files, retries on failure, never overwrites an old copy, logs every attempt | Lets you trace any number back to the exact file it came from | **Implemented and tested** in practice: 61 downloads, 0 failures | `pipelines/ingest.py`, log at `data/raw/manifest.jsonl` |
| Cleaner | Checks files for impossible values, unifies team names, works out actual starting QBs, attaches snap shares to injury reports | Garbage in, garbage out | **Implemented and tested** | `pipelines/clean.py` |
| Team reference | Stadium locations, time zones, relocations | Needed for travel and time-zone features | Implemented; time-zone logic tested | `pipelines/teams.py` |
| Feature builder | Turns past games into pregame numbers per matchup (195 columns) | This is what the models "see" | **Implemented and tested**, including a test proving it never uses future information | `features/build.py` |
| Elo ratings | A classic team-strength rating updated after every game | Strong, simple benchmark | **Implemented and tested** | `models/elo.py` |
| Models | Logistic regression, LightGBM, ensemble, baselines, market benchmark | Produce the probabilities | **Implemented and tested** on 3,375 unseen past games | `models/zoo.py` |
| Backtest | Replays history season by season and scores every model | The only honest way to measure accuracy | **Implemented and tested**; a test confirms it never trains on the season it scores | `evaluation/backtest.py`, `evaluation/metrics.py` |
| Trend tests | Checks 20 hypotheses with statistical safeguards | Separates real patterns from coincidences | Implemented; the core maths is unit-tested | `analysis/trends.py` |
| Prediction engine | Predicts upcoming games, adds uncertainty ranges, explanations, "what-if" scenarios and confidence labels; archives everything | Produces what you read | **Implemented and tested** | `backend/predict.py` |
| Reproduction check | Re-creates archived predictions from saved inputs and the saved model | Proves predictions weren't altered after the fact | **Implemented and tested**: 28 of 28 new predictions reproduce exactly | `backend/reproduce.py` |
| Data-quality report | Coverage, missing values, content-based freshness checks, cross-checks against an independent table | Tells you whether the data can be trusted today | Implemented and tested | `pipelines/quality.py` → `reports/data_quality.json` |
| Dashboard | Nine-screen web page | How you use the system | Implemented. Data contents are tested automatically; layout was checked by rendering screenshots, not by automated tests | `app/template.html`, `app/export.py` → `app/dist/index.html` |
| Database | A queryable copy of all tables for anyone who knows SQL | Optional, for analysts | Implemented; lightly tested | `backend/db.py` → `data/lab.duckdb` |
| Web API | A small service other programs can ask for predictions | Optional, for future apps | Implemented and tested locally, but **not running anywhere** | `backend/api.py` |
| One-command runner | Runs every step in order and writes a log | Makes refreshes repeatable | Implemented; used 4 times | `scripts/run_pipeline.py`, logs in `logs/` |
| Automated tests | 25 checks covering leakage, reproducibility, data fixes, dashboard values | Catches mistakes | **25/25 passing** | `tests/` |

### Status summary

| Category | Items |
|---|---|
| **Fully implemented and tested** | Downloading and cleaning nflverse data; leak-free features; Elo; logistic regression; LightGBM; ensemble; market benchmark; season-by-season backtest; calibration measurement; append-only prediction archive; reproduction check; data-quality checks |
| **Implemented, not fully tested** | Dashboard layout and interactions (rendered and inspected by hand at desktop and phone widths, no automated visual tests); web API (tested only in a simulated server); DuckDB database |
| **Partially implemented** | Injury handling: built and measured, but it didn't improve predictions, so the main model doesn't use it. QB injuries count only through the "listed starter". "What-if" scenarios: QB out, neutral site and equal rest only. Weather: past weather analysed, not used for predictions |
| **Planned but not implemented** | Projected scores; weather forecasts; opponent-adjusted statistics; coaching and scheme features; news extraction; line-movement analysis; automatic scheduled refreshes; a hosted live website |
| **Blocked by missing credentials, data or infrastructure** | Bright Data (no account key); The Odds API (needs key); Open-Meteo/NWS weather, ESPN, NFL.com and Pro-Football-Reference (all blocked by the network rules of the cloud computer where this was built) |

---

## Part 3 — The data

### Sources actually connected
All come from **nflverse**, downloaded automatically by the pipeline. They are free and need no account or key. Every file was downloaded on **21 Oct 2026, 7:18–7:19 PM Eastern** and not since; completed seasons are kept and only current-season files re-download on later runs.

| Source | What it provides | Kind | Coverage (measured) | Gaps and concerns |
|---|---|---|---|---|
| **Schedules & results** | Every game: date, kickoff, stadium, roof, final score, rest days, listed starting QBs, coaches, betting lines (moneyline, spread, total), game-time temperature and wind | Real; historical plus current | 7,548 games 1999–2026 (7,369 completed). Betting lines from 2006 (82% of 2006 games, 73% of 2008, ~100% from 2009) | **Betting lines have no timestamp**, so we can't tell whether a line is opening, closing or Wednesday's. The **"listed starting QB" was wrong for 108 completed team-games** (37 in 2024); these are now corrected from play data. For upcoming games the listed QB is only a projection |
| **Play-by-play** | Every play, with **EPA** (expected points added, explained in the glossary) | Real; historical plus 2026 through Week 6 | 24 seasons (2003–2026), 821,457 offensive plays, 12,650 team-games. No completed game is missing | 2026 matches nflverse's separate team totals exactly for sacks and interceptions; EPA agrees closely (correlation 0.965) |
| **Injury reports** | Weekly status (Out / Doubtful / Questionable) and practice participation | Real; historical plus current | Used for 2013–2026: 72,748 report lines, 5,672 players. (2009–2012 downloaded but not usable; see snap counts) | **Weekly only, with no publication times**, so Wednesday and Friday reports can't be told apart. **Injured-reserve players never appear.** At download time, only 2 of 28 teams playing Week 7 had a report |
| **Snap counts** | Share of plays each player was on the field | Real | 2013–2026 usable | **The 2012 file is empty** (an nflverse gap), so injury features start in 2013 |
| **Depth charts** | Who is first, second and third string at each position, with a timestamp | Real; current only | 2026 only; latest snapshot 21 Oct 2026, 8:53 AM Eastern | Used to find backup QBs and to flag disagreements with the schedule's listed starter |
| **Player ID list** | Links a player's ID in one dataset to his ID in another | Real | All players | 99.8–100% of regular players matched |
| **Team box-score stats** | Team totals per game | Real; 2026 only | 186 team-games | Used only to cross-check our own numbers |

**Are predictions using real data or placeholders?** Real data only. I found no placeholder, sample or synthetic values in any prediction, chart or table. The project does contain these **hand-set values**, which are assumptions rather than data:
- stadium latitude/longitude, used for travel distance (approximate);
- team colours;
- a "generic league average" used only for the first season, 2003, before there is a previous season to learn from;
- a "replacement-level QB" starting value: a QB with almost no NFL history is assumed to be about as good as a typical backup until he plays;
- Elo settings taken from a published method (FiveThirtyEight) and never tuned on test data.

**Can I verify the data myself?** Yes. The Data health screen shows coverage and checks. For a spot check, I confirmed Super Bowl XLI (Colts 29–17 Bears) and Super Bowl LIX (Eagles 40–22 Chiefs) are recorded correctly. You can check any score by opening `data/clean/games.parquet` with DuckDB (Part 10) or by asking me.

### How Bright Data and the Claude skills were used
- **Bright Data: not used at all.** The plugin's 21 skills are installed, and I read their instructions. They all need a Bright Data account key and command-line tool, neither of which exists in this environment, and Bright Data's servers were blocked. No Bright Data call was ever made. It appears in `configs/sources.toml` as a disabled source.
- **Other Claude skills:** only `artifact-design` was used, to follow the rules for publishing the dashboard. A headless web browser was used to screenshot the dashboard for checking. Nothing else from the skill list was needed.

### Sources proposed but never connected
ESPN's public data feed, NFL.com stats and injury pages, Pro-Football-Reference, Open-Meteo weather, the US National Weather Service, The Odds API, Kaggle datasets and Bright Data. Each was tested and returned "blocked" (403) or needs a key. Details and reasons: `docs/data-source-audit.md`.

---

## Part 4 — How to read the dashboard

The dashboard has nine tabs along the top: **Overview, Weekly picks, Matchup lab, Teams, Players & injuries, Trend discovery, Model lab, Data health, Archive**. The header also shows three small labels:
- **"snapshot … old"** — how long ago the page was built. It is computed when you open it, so it keeps getting older.
- **"… data check(s) to review"** — data problems found at build time. Hover to read them.
- **"model lr-…"** — which saved model made the predictions.

### First, the key ideas (with HYPOTHETICAL examples)

**Win probability.** *HYPOTHETICAL:* "Bills 65%, Dolphins 35%."
- It **does** mean: in many games where the model says 65%, the favourite should win about 65 of every 100.
- It **does not** mean the Bills will win, that they'll win by a lot, or that the model is 65% sure of anything. A 35% underdog winning is normal: it should happen about once every three such games.

**Predicted winner.** Simply the team above 50%. A 51% pick and an 85% pick are both "the predicted winner", yet they are very different statements. Always look at the percentage, not just the name.

**Confidence (High / Medium / Low).** This is how much to trust the *estimate*, not how likely the team is to win. It is based on how much the system's four models disagree, and drops one level when the starting QB is in doubt. *HYPOTHETICAL:* a 52% game can be **High** confidence ("all models agree it's a coin flip"), and an 80% game can be **Low** ("models disagree; the true number might be 70% or 88%"). In past games, Low-confidence games really were harder: the model got 59% of them right, versus 67% of High-confidence games.

**Model-estimation range** (the dashed lines on each bar). If the model were retrained on slightly different samples of history, its answer would land inside this range 90% of the time. It shows uncertainty in the *model*, not the range of possible outcomes. It does not cover missing information such as an unannounced injury.

**Projected score.** **Does not exist** in this project. The "spread" and "total" shown come from the betting market.

**Model uncertainty vs injury impact vs feature importance.**
- *Model uncertainty* = the estimation range plus model disagreement.
- *Injury impact* = only shown as "what-if" scenarios for quarterbacks. Other injuries are listed, but the model doesn't use them (they didn't improve predictions).
- *Feature importance* = which factor groups pushed this game's probability up or down (the "Why the model leans this way" panel). It describes the model's reasoning, not proof of cause.

**Model-versus-market disagreement.** The "market" is the betting odds converted into percentages, with the bookmaker's built-in profit margin removed. *HYPOTHETICAL:* model says Jets 55%, market says Jets 67%. Historically, when they differ, the market has been right more often, so treat a big gap as "the model may be missing news" rather than "the market is wrong."

### Screen by screen

**1. Overview**
- **What you see:** this week's games with probability bars; a "How good is it, really?" box; the biggest model–market gaps; an "Availability watch" listing quarterback doubts; and "Changes since previous run".
- **Important numbers:** the two log-loss figures in the "How good" box (explained in Part 6). "As deployed" is 0.6300 and the market is 0.6125; lower is better.
- **Pay attention to:** the Availability watch. Five games have a "QB conflict".
- **Ignore for now:** the exact log-loss decimals.
- **Answers:** "What does the model think this week, and how much should I trust it?"

**2. Weekly picks**
- **What you see:** every game in the chosen week. Dropdowns: **Week** (7 or 8), **Sort** (Kickoff / Favourite strength / Uncertainty / Model–market gap / Model disagreement) and a **Team** search box. Each game shows the bar, the pick, the estimation range, the market's number, the three biggest factor blocks, warnings, and a mini-chart of all five models. Click **"Open matchup lab →"** for detail.
- **Pay attention to:** the confidence label, yellow warning lines, and games where the market tick sits far from the model's split.
- **Ignore for now:** the small numbers in square brackets after each factor (the bootstrap range), unless a factor is marked **uncertain**.
- **Answers:** "Which games are close, which are lopsided, and where is the model least reliable?"

**3. Matchup lab** (choose a game with the **Game** dropdown)
- **What you see:**
  - both teams' win probabilities;
  - a "waterfall" chart starting from a typical home team (57%) and adding each factor block;
  - all five models side by side;
  - **Scenario simulations** (QB unavailable, neutral site, equal rest);
  - a long **Team strength comparison** table;
  - a 2026 game-by-game chart;
  - rest, travel and venue details;
  - recent head-to-head games (context only, not used by the model);
  - the injury report for both teams.
- **Pay attention to:** the scenario rows, especially "X unavailable → Y starts". They show how much the prediction depends on the QB.
- **Ignore for now:** most of the 20-row strength table. "Net EPA/play" and "Point diff/game" are enough to start.
- **Answers:** "Why does the model favour this team, and what would change its mind?"

**4. Teams**
- **What you see:** a sortable table of all 32 teams (click a column title to sort); clicking a team opens its profile with an Elo chart, a game log (completed and upcoming games) and a season-by-season history.
- **Important numbers:** **Elo** (about 1500 is average; higher is stronger) and **Net EPA** (positive is better than average per play).
- **Note:** the game log is the only place the full remaining 2026 schedule appears. The prediction screens cover only Weeks 7 and 8.

**5. Players & injuries**
- **What you see:**
  - a table of this week's starting QBs, with each QB's rating, his backup, and the team's win chance with and without the starter;
  - injury reports filtered by **Team** and **Week**;
  - a "Snap-count regulars" table filtered by **Team**.
- **Pay attention to:** the "Δ" column in the QB table. For example, it estimates Detroit's win chance drops about 19 points if Jared Goff can't play and Joshua Dobbs starts.
- **Caution:** non-QB injuries are listed but have no win-probability effect in the model.

**6. Trend discovery** — explained in Part 8.

**7. Model lab**
- **What you see:**
  - a leaderboard of all models;
  - head-to-head comparisons with uncertainty bars;
  - "ablations", which show how much worse the model gets when a group of information is removed;
  - a calibration chart (**Model** dropdown);
  - log loss by season;
  - accuracy by favourite strength;
  - performance splits;
  - a by-team table;
  - confidence-tier results;
  - which model was "as deployed" each season;
  - a "Where two models disagree most" explorer (**A** and **B** dropdowns).
- **Pay attention to:** the "As deployed" row and the Market row.
- **Ignore for now:** ensemble weights, model-version details.

**8. Data health**
- **What you see:**
  - checks on the data's actual contents (results up to date? injury reports in? lines present? depth chart recent?);
  - the starting-QB correction count;
  - reproducibility status;
  - a source table;
  - missing-value bars;
  - a cross-check against an independent table;
  - coverage by season;
  - the feature dictionary.
- **Pay attention to:** any "review" label. On this snapshot one appears: only 2 of 28 Week 7 teams had injury reports.
- **Note:** "Last success" in the source table is the *download* time. It does not mean the contents are current; the checks above it answer that.

**9. Archive**
- **What you see:** every stored prediction, including old versions. Each game currently has revision 1 (before the audit) and revision 2 (after). The Reproducible column shows "yes" for the 28 new ones and "no" for the 28 pre-audit ones. Below that is this season's Weeks 1–6, predicted by the backtest, with ✓/✗ marks.
- **Example of a revision:** KC @ SEA changed from a slight SEA lean to KC 51% after the audit's data fixes.
- **Answers:** "Did the forecast change, and was it right?" Results appear here only after the pipeline is re-run once the games are played.

---

## Part 5 — The models, in ordinary language

All models below were **trained on real NFL games (2005 onward)** and **tested on games they had not seen**.

| Model | What it learns from | How it predicts | Strengths | Weaknesses |
|---|---|---|---|---|
| **Home-field only** (baseline) | How often home teams win | Always gives the home team the same chance (about 56–57%, learned from past seasons) | A floor: anything useful must beat it | Knows nothing about the teams |
| **Record + point differential** (baseline) | Season win % and points scored minus allowed, plus venue and rest | Weighs those few numbers | Easy to understand | Scores and records are noisy, especially early in a season |
| **Elo** | Every past result and margin | Each team has a rating; the winner takes points from the loser, more for bigger or unexpected wins. Ratings move part-way back to average each offseason. *HYPOTHETICAL:* a 1600 team at home vs a 1500 team is about a 70% favourite | Simple, transparent, surprisingly strong | Ignores *how* teams win, and doesn't know when a star QB is out |
| **Elo + situational** | Elo plus rest, travel, bye weeks, etc. | Weighs Elo with those factors | Adds schedule context | Did not beat plain Elo |
| **Logistic regression** (*currently in use*) | 33 pregame numbers: Elo, play efficiency (EPA), point differential, recent form, starting-QB rating, special teams, turnovers, sacks, rest, travel, venue | Gives each number a weight learned from history, adds them up, and converts the total to a percentage. *HYPOTHETICAL:* "better QB +X, extra rest +Y, playing away −Z" | Transparent, stable, well calibrated | Treats factors as simply adding up; several inputs overlap heavily |
| **Logistic + injuries** | Same, plus how many regular players are listed Out/Doubtful | Same method | Uses injury reports | Did not improve predictions; reports miss injured-reserve players |
| **LightGBM** ("gradient boosting") | The same 33 numbers | Builds hundreds of small yes/no decision trees, each fixing the previous ones' mistakes. *HYPOTHETICAL:* "if QB rating is low AND on the road, lower the chance" | Can find interactions between factors | Picked the winner most often (65.2%) but its probabilities were less reliable than logistic regression's |
| **Stacked ensemble** | Out-of-sample predictions of Elo, logistic and LightGBM | Learns how much to trust each; currently about two-thirds logistic | Combines viewpoints | Statistically no better than logistic alone |
| **Market benchmark** | Betting odds | Converts the moneyline to a percentage and removes the bookmaker's margin | The strongest number in the project | Not a model the project built; the line's timing is unknown |
| **Ensemble + market blend** | Ensemble and market | Weighs the two | Tests whether the model adds anything to the market | It doesn't: it puts almost all weight on the market |

### Terms that apply to this project
- **Feature engineering:** turning raw history into pregame numbers. *Example:* rather than "the Ravens scored 31 last week", the system computes "the Ravens' offence has been averaging +0.06 expected points per play, weighted toward recent games".
- **Calibration:** whether the percentages mean what they say (Part 6).
- **Data leakage:** accidentally letting a model peek at information from after kickoff, such as using a team's season-end stats to predict its Week 3 game. Leakage makes a model look brilliant in testing and fail in real life. The project tests for this directly: it deletes everything after a date, rebuilds, and confirms that nothing about earlier games changes.

### Which model makes the displayed predictions?
**Logistic regression.** The project's selection rule is: pick the most accurate model, but if a simpler model is not *measurably* worse, prefer the simpler one. The ensemble was a hair more accurate, but not measurably, so logistic regression was chosen.

The dashboard also shows Elo, LightGBM, the ensemble and the market **for comparison only**; they are not averaged into the headline number. The saved model is version `lr-6c58871e-34b6e7c8`, trained on 5,776 games from 2005 through Monday 19 Oct 2026.

---

## Part 6 — How well it actually performs

### Was the testing done properly?
**Yes. This is a genuine chronological backtest.** For each season, the models were trained only on earlier seasons and tuned on the season just before. They then predicted that season's games using only pregame information. Two automated tests check this:
- one confirms no model ever trains on the season it's scored on;
- one confirms that deleting the future doesn't change any past prediction input.

**Two honest caveats:**
- **The backtest knows who actually started at QB.** That is fair for a kickoff-time forecast. But an early-week forecast only knows last week's starter, and testing that version made the model measurably worse (see "Information timing" below).
- **The market's odds have no timestamp.** The comparison with the market is therefore a comparison at roughly kickoff time.

### The metrics in plain English
- **Accuracy:** the share of games where the team given over 50% won. 64.6% means about 2 of every 3 picks were right.
- **Brier score:** for each game, take (predicted probability − what happened)², where "what happened" is 1 for a win and 0 for a loss, then average. *HYPOTHETICAL:* saying 70% for a team that wins costs (0.7 − 1)² = 0.09; saying 70% for a team that loses costs (0.7 − 0)² = 0.49. Always saying 50% scores 0.25. **Lower is better.**
- **Log loss:** like Brier, but much harsher on confident mistakes. Saying 95% for a team that loses is punished heavily. A coin flip (always 50%) scores 0.693. **Lower is better.**
- **Why not just accuracy?** Accuracy treats a 51% pick and a 90% pick the same. Brier and log loss reward *good probabilities*: confident when it should be, cautious when it should be. Only compare these numbers within the same set of games, as below.
- **Calibration:** whether a "60%" really happens about 60% of the time. Measured as the average gap between predicted and actual rates ("calibration error"; smaller is better).

### Measured results — 3,375 games, 2014 through Week 6 of 2026, identical games for every model

| Model | Games | Winners picked | Brier | Log loss | Calibration error |
|---|---|---|---|---|---|
| **Market** (betting odds) | 3,375 | **66.0%** | **0.2123** | **0.6125** | 1.7% |
| Ensemble + market blend | 3,375 | 66.0% | 0.2126 | 0.6130 | 1.5% |
| Stacked ensemble | 3,375 | 64.8% | 0.2180 | 0.6255 | 2.1% |
| **Logistic regression** (in use) | 3,375 | 64.6% | 0.2182 | 0.6258 | 2.2% |
| LightGBM | 3,375 | 65.2% | 0.2194 | 0.6296 | 1.6% |
| **"As deployed"** (see below) | 3,375 | 64.6% | 0.2201 | 0.6300 | 2.4% |
| Elo | 3,375 | 64.7% | 0.2212 | 0.6328 | 2.5% |
| Elo + situational | 3,375 | 64.0% | 0.2221 | 0.6346 | 2.2% |
| Record + point differential | 3,375 | 63.9% | 0.2224 | 0.6353 | 2.5% |
| Home-field only | 3,375 | 55.1% | 0.2476 | 0.6884 | 1.7% |
| Logistic + injuries | 3,109 (2015 on) | 64.3% | 0.2194 | 0.6286 | 2.8% |

**What "as deployed" means, and why it's the honest number.** Choosing the best row of this table *after* seeing it flatters the winner. "As deployed" replays history: at the start of each season it uses whichever model the selection rule would have picked from earlier seasons only. It would have used Elo for most seasons up to 2022, then logistic regression from 2023. **That 0.6300 is the realistic track record.**

**Key comparisons**, with a 95% "plausible range" for the difference; if the range includes zero, the difference could easily be luck:
- As deployed vs Elo: −0.0028 (range −0.0065 to +0.0010) → **not a reliable improvement**.
- Logistic vs Elo: −0.0070 (range −0.0127 to −0.0015) → a real improvement, but this model was chosen with hindsight.
- As deployed vs market: +0.0175 (range +0.011 to +0.024) → **the market is clearly better.**
- Adding the model to the market: +0.0005 (range −0.0008 to +0.0017) → **adds nothing.**
- Adding injuries to logistic: +0.0013 (range −0.0017 to +0.0047) → **no help.**

**Calibration (logistic regression).** When it said 70–80%, home teams won 75.0% (average prediction 74.7%). At 80–90% they won 82.7% (predicted 83.8%). At 50–60% they won 51.4% (predicted 55.2%). Overall the percentages are trustworthy to within a few points. The weak spots:
- **Weeks 1–4:** 60% winners, calibration error 5.3%, versus 66% and 1.7% from Week 5 on.
- **Neutral-site games:** only 70 of them, calibration error 10%.
- **2018–2021:** home teams were over-predicted while home-field advantage shrank.

**Information timing (measured).** Replacing the actual starting QB with last week's starter made log loss 0.0044 worse (range +0.0022 to +0.0067). That is more than half the difference between logistic regression and Elo. *(Corrected 23 Oct 2026: the first measurement, 0.0067, was inflated by a bug that compared a weaker model setting against the tuned one.)* **Early-week predictions are weaker than these backtest numbers.**

**This season so far (small sample).** On 92 games in 2026, logistic regression scored 0.649 log loss versus the market's 0.661. That is too few games to mean anything; past single seasons swing by more than this.

### How much evidence is there to trust it?
- **Strong evidence** that its probabilities are honest (well calibrated) and that it is much better than guessing or "always pick the home team".
- **Weak evidence** that it is better than a plain Elo rating.
- **Strong evidence** that it is *not* better than the betting market.
- **No live track record yet.** Its first real, unseen games are Week 7, starting Thursday 22 Oct 2026.

---

## Part 7 — One real prediction traced through the system

**Game:** Cincinnati Bengals at Baltimore Ravens, Week 7, Sunday 25 Oct 2026, 1:00 PM Eastern, M&T Bank Stadium (outdoors). Archive record `2026_07_CIN_BAL`, revision 2, made 21 Oct 2026 at 8:04 PM Eastern by model `lr-6c58871e-34b6e7c8`. I re-created this probability from the saved inputs and saved model and got exactly the same number (40.72%).

**What was known when it was made**
- Results through Monday Night Football of Week 6. Records: Baltimore 4–2, Cincinnati 3–2.
- **Listed starting QBs:** Tyler Huntley (BAL) and Joe Burrow (CIN). **Warning:** Baltimore's latest depth chart lists **Lamar Jackson** as QB1, so the schedule and depth chart disagree. I cannot verify who will start; check team news.
- **Rest:** Baltimore 7 days, Cincinnati 14 days (coming off a bye). Divisional game. Cincinnati travels 423 miles with no time-zone change.
- **Injury reports:** neither team's Week 7 report was published yet, so they were not counted (marked missing rather than assumed healthy).
- **Betting line:** Cincinnati −120, Baltimore +100, spread Cincinnati −1.5, total 48.5. After removing the bookmaker margin, Baltimore 47.8%.
- **Weather:** no forecast available. The model has no weather input.

**Inputs used (from the saved snapshot)**
- **Elo:** BAL 1557, CIN 1526.
- **Net EPA per play** (offence minus defence, recent-weighted): BAL +0.072, CIN +0.021.
- **Weighted point differential per game:** BAL +2.7, CIN +1.0.
- **QB rating** (expected points per dropback, recent-weighted): Huntley −0.016, Burrow +0.123.
- **Special-teams expected points per game:** BAL −0.29, CIN +0.06.

**Which model and what it said:** logistic regression gives **Baltimore 40.7%, Cincinnati 59.3%**. The other models, for comparison: Elo 61.3% Baltimore, LightGBM 46.5%, ensemble 44.3%, market 47.8%.

**Why: the factor breakdown actually stored**

| Factor block | Effect on Baltimore's chance | 90% range | Behind it |
|---|---|---|---|
| Starting typical home team | 56.8% | — | Home teams' historical average in the model |
| Starting quarterback | −9.4 points | −11.3 to −6.5 | Huntley rated well below Burrow |
| Venue, rest & travel | −7.5 points | −12.0 to −5.2 | Cincinnati off a bye with 7 extra days of rest; divisional game |
| Team strength (Elo, efficiency, results, form) | +3.4 points | −0.0 to +6.0 (**uncertain**) | Baltimore slightly better overall |
| Special teams, turnovers & sacks | −2.7 points | −5.0 to −0.3 | Baltimore's special teams have been poor |
| **Result** | **40.7%** | estimation range 34–46% | |

**Confidence: Low.** The models disagree by 9 points (Elo likes Baltimore; logistic does not), and the QB is in doubt.

**What-if simulations (stored):**
- If Huntley doesn't start and Jackson does → Baltimore 47.3%.
- If Burrow is out (Joe Flacco starts) → Baltimore 54.8%.
- Neutral site → Baltimore 31.1%.
- Equal rest → Baltimore 47.6%.

**What this teaches**
- The biggest swing factor is the QB, and that input is uncertain.
- The "Lamar Jackson starts" scenario lands almost exactly on the market's number. That suggests the market may expect Jackson to play. *(An interpretation, not a fact.)*
- The model also gives Cincinnati a large bye-week boost. In the trend tests, bye weeks gave no reliable edge beyond what the market already prices, so the market may be right to discount it.

**What was missing:** a confirmed starter, injury reports, a weather forecast, and the time the betting line was captured.

**How to judge it later:** after the game, re-run the pipeline; the result attaches in the Archive tab. One game proves little. A 41% team winning is normal. Judge the system over many games, using the same scores as Part 6 and comparing against the market.

---

## Part 8 — Trends and patterns

### How the system avoids being fooled
- **Compares against a strong control.** Each idea is tested on whether it predicts results **beyond** what the betting market (or Elo) already expects. "Teams off a bye win more" is useless if the odds already account for it.
- **Corrects for testing many ideas.** With 20 tests, a few will look significant by luck. A correction method (Benjamini–Hochberg; q-value below 0.10) raises the bar.
- **Checks persistence.** The pattern must point the same way in 2006–2015 and 2016–2026.
- **Checks unseen data.** It must improve predictions on 2016+ games when learned only from 2006–2015.
- **Accounts for clustering.** Uncertainty is calculated by resampling whole weeks, because games in the same week share conditions.

### Findings (2006–2026 unless noted; about 5,300 games each)

**Supported, and already used by the model**

| Pattern | Evidence | Improves unseen predictions? | Caveats |
|---|---|---|---|
| **Starting-QB quality predicts wins beyond Elo** — about 4.3 percentage points per standard step of QB rating | Very strong (q < 0.001), same direction in both halves | Yes | Already priced by the market |
| **Extra rest helps beyond Elo** — about 1.7 points per standard step of rest difference | Moderate (q = 0.05), both halves | Yes, slightly | Not an edge against the market |

**Supported association, not a betting edge**

| Pattern | Evidence | Caveats |
|---|---|---|
| **Home-field edge has shrunk since 2020** — about 3.6 points smaller beyond team strength; home teams won 53.8% of 1,739 games from 2020 vs 57.1% before | q = 0.05 | Can't be tested on earlier seasons; partly 2020's empty stadiums. Home win rate by season since 2017: 57.0, 60.5, 52.0, 50.4, 51.1, 56.6, 55.8, 52.4, 53.8, 52.8% |

**Not supported** — no reliable effect beyond the betting market:
- road teams off a bye (346 games; won 50.3% vs 45.4% expected by the market, which looks good but could easily be chance);
- home teams off a bye;
- teams on a short week;
- west-coast teams in 1 PM Eastern games (252 games);
- favourites in divisional games;
- heavy favourites (613 games; won 85.8% vs 84.7% expected);
- recent "hot" form;
- turnover luck;
- prime-time home teams;
- long road trips;
- quarterback changes;
- dome teams in the cold (only 90 games, and it uses actual rather than forecast temperature);
- injury load (2013+);
- Elo disagreeing with the market;
- efficiency stats beyond the market.

The verdict on these: **the market already prices them.** This is common in sports analytics and is a real finding, not a failure.

**Exploratory charts (descriptive only, not tested):**
- **Wind:** in games with 21+ mph wind (92 games), scoring came in 1.7 points under the betting total on average. In 0–5 mph games it came in 1.4 points over. The uncertainty is large and these are *observed* winds, not forecasts.
- **Temperature vs totals:** no clear pattern.
- **Rest difference vs market:** near zero everywhere.

---

## Part 9 — Files and terms

### The files that matter

| File / folder | What it's for | Edit it? | Type | What breaks if changed wrongly |
|---|---|---|---|---|
| `README.md` | Quick start and status | Optional | Documentation | Nothing |
| `docs/PROJECT_GUIDE.md` | This guide | Optional | Documentation | Nothing |
| `docs/audit-2026-10-21.md`, `docs/methodology.md`, `docs/data-source-audit.md` | Audit findings, methods, source details | No | Documentation | Nothing |
| `configs/sources.toml` | Which data sources are on/off and how often they refresh | **Yes, carefully** (e.g. to enable a source once you have a key) | Configuration | Downloads fail or the wrong files load |
| `.env.example` | Template for secret keys (Bright Data, Odds API) | Copy it to `.env` and fill in; never share `.env` | Configuration | Keys leak if shared |
| `requirements.txt` | Exact versions of the Python add-ons needed | Rarely | Configuration | The project may not install or run |
| `scripts/run_pipeline.py` | The one command that refreshes everything | No | Code | Refreshes stop working |
| `app/dist/index.html` | **The dashboard**, ready to open | No (it's regenerated) | Generated web page | Overwritten on the next run anyway |
| `reports/backtest_latest.json`, `reports/trends.json`, `reports/data_quality.json` | Latest evaluation, trend and data-quality results | No | Generated results | The dashboard shows wrong numbers until the next run |
| `data/archive/predictions.parquet` | **Permanent record of every prediction** | **Never** | Data | Lose the ability to check past predictions |
| `data/archive/feature_snapshots.parquet` | The exact inputs behind each prediction | **Never** | Data | Predictions become unreproducible |
| `models/registry/` | Saved trained models, one folder per version | **Never** | Data (saved models) | Same as above |
| `data/raw/` | Untouched downloads plus `manifest.jsonl` (download log) | Never | Data | Lose the audit trail |
| `data/clean/`, `data/features/` | Intermediate tables | No (regenerated) | Data | Rebuilt on the next run |
| `logs/` | A record of each pipeline run | No | Logs | Nothing |
| `tests/` | The 25 automated checks | Only when adding checks | Code | Mistakes go undetected |
| `pipelines/`, `features/`, `models/*.py`, `evaluation/`, `analysis/`, `backend/`, `app/template.html`, `app/export.py` | The program code | Only with help | Code | Wrong predictions, failed runs |

### Glossary (20 terms)

1. **nflverse** — a free, volunteer-run public collection of NFL data; the project's only data provider.
2. **Pipeline** — the chain of steps from downloading data to building the dashboard.
3. **Play-by-play (PBP)** — a record of every play: down, distance, result.
4. **EPA (Expected Points Added)** — how much a play changed a team's expected points. *Example:* a 3rd-and-8 completion for a first down might be +2.0; an interception −4.0. Averaged per play, it measures efficiency better than yards.
5. **Success rate** — the share of plays with positive EPA.
6. **Feature** — one pregame number the model uses, e.g. "rest-day difference".
7. **Elo rating** — a team-strength score that rises with wins (more for upsets and blowouts) and falls with losses; about 1500 is average.
8. **Logistic regression** — a model that weighs features, adds them up and converts the total into a probability. Used for the live predictions.
9. **Gradient boosting (LightGBM)** — a model built from many small decision trees, each correcting the last.
10. **Ensemble** — a model that combines other models' predictions.
11. **Market-implied probability** — the betting odds converted to a percentage, with the bookmaker's margin ("vig") removed.
12. **Backtest** — testing a model on past games as if predicting them at the time.
13. **Walk-forward** — the backtest style used here: train on earlier seasons, predict the next, move forward a season, repeat.
14. **Data leakage** — accidentally using information from after kickoff; it makes tests look better than reality.
15. **Accuracy** — the share of games where the favoured team won.
16. **Brier score** — the average squared gap between predicted probability and outcome; lower is better.
17. **Log loss** — like Brier but punishes confident mistakes more; 0.693 equals coin-flipping; lower is better.
18. **Calibration** — whether predicted percentages match how often things actually happen.
19. **Bootstrap** — re-running an analysis many times on reshuffled samples of the data to see how much the answer wobbles; used for the estimation ranges and the 95% ranges.
20. **Feature snapshot / model version** — the saved exact inputs, and the saved exact trained model, behind a prediction. Together they let anyone reproduce it.

---

## Part 10 — Practical user guide

### 1. Opening the application
- **Easiest:** open https://claude.ai/artifact/NeKDWb7X4bWy9pwRmHC44b while signed in to Claude. It is private until you use its Share menu.
- **Offline copy:** unzip `nfl-predictive-intelligence-lab.zip`, open the `nfl-lab` folder, then `app/dist/`, and double-click `index.html`. Everything is built into the file; only the fonts need internet.

### 2. Checking that the data is current
1. Look at the header label **"snapshot … old"**. If it says more than about a day, the predictions don't reflect recent news.
2. Open the **Data health** tab → **"Checks on the data itself"**. Every row should say "ok". A "review" row explains the problem (e.g. "2/28 teams playing week 7 have a report").
3. Compare with real-world news: check each team's announced starting QB, especially games marked **QB conflict**.

### 3. Viewing the upcoming schedule
- **Weekly picks** tab → **Week** dropdown → 7 or 8.
- For later weeks: **Teams** tab → click a team → the game log lists the remaining games, marked "upcoming". Weeks 9–18 have no predictions yet.

### 4. Reading a week's predictions
1. **Weekly picks** → choose the Week.
2. Set **Sort** to "Kickoff", or "Model–market gap" to see disagreements first.
3. For each game read, in order:
   - the percentage;
   - the confidence label;
   - any yellow warnings;
   - where the yellow market tick sits;
   - the top factors.

### 5. Opening a detailed matchup
- Click **"Open matchup lab →"** under a game, or go to **Matchup lab** and choose from the **Game** dropdown.

### 6. Understanding injuries and explanations
- **Matchup lab** → "Why the model leans this way" (factor blocks, with "uncertain" tags) and "Scenario simulations" (hover a row to see how it was calculated).
- **Players & injuries** → QB table (with/without starter) and the injury reports (**Team** and **Week** dropdowns).
- Remember: only quarterback availability changes the model's probability.

### 7. Reviewing historical performance
- **Model lab:** the leaderboard (focus on "As deployed" vs "Market"), the calibration chart (**Model** dropdown), and log loss by season.
- **Archive:** this season's Weeks 1–6 with ✓/✗ marks.

### 8. Checking the system works correctly (needs a computer with Python, or ask me)
Open a terminal: on Mac, the **Terminal** app; on Windows, **PowerShell**. Go into the unzipped folder, then run the tests and the reproduction check:

```bash
cd path/to/nfl-lab
python3 -m pip install -r requirements.txt
python3 -m pytest -q
python3 -m backend.reproduce
```
- `cd` moves into the folder; replace `path/to/` with where you unzipped it.
- `pip install` installs the add-ons; it is needed once.
- `pytest` should end with "25 passed".
- The reproduction check should show 28 "reproduced" and 28 "not reproducible: … (pre-audit record)".

On Windows, use `python` instead of `python3` if `python3` isn't recognized. The project was built with Python 3.13; that is the safest version to install.

### 9. Refreshing data and predictions
From the same folder:

```bash
python3 scripts/run_pipeline.py                  # full refresh incl. re-testing all models (~1 minute after the first download)
python3 scripts/run_pipeline.py --skip-backtest  # quick in-week refresh: new injuries, depth charts, results
```
- The first run re-downloads about 440 MB of data, because the zip excludes raw data to stay small.
- Afterwards, open `app/dist/index.html` again.
- Nothing refreshes automatically. A good rhythm: Wednesday evening, Friday evening and Sunday morning in season.
- New predictions are added as new revisions; old ones are kept.
- Re-publishing the online dashboard is something I can do for you.

**Optional extras:**
- **Prediction API:** `uvicorn backend.api:app --port 8000`, then visit `http://127.0.0.1:8000/predictions?week=7` in a browser.
- **SQL database:** `duckdb data/lab.duckdb` (needs the DuckDB program installed separately).

### 10. Recovering from common errors

| Symptom | Likely cause | What to do |
|---|---|---|
| `No module named ...` | Add-ons not installed | `python3 -m pip install -r requirements.txt` |
| Lines in the run log like "FAILED ... fetch failed" | Internet or nflverse temporarily down | Re-run later. The previous good copy is kept; `data/raw/manifest.jsonl` lists failures |
| `SchemaError` during the clean step | nflverse changed a file's format | Don't edit data files; ask for help. The check stops bad data reaching predictions |
| Tests fail | Something changed or broke | Note the failing test's name and ask; don't trust new predictions until fixed |
| Reproduction check shows `MISMATCH` | Saved model and inputs no longer match an archived prediction | Serious; stop and investigate |
| Errors loading saved models | Different add-on versions | Install the exact versions in `requirements.txt` |
| Dashboard opens with plain fonts | No internet for fonts | Cosmetic only |
| Dashboard numbers didn't change after a run | No new data, so no new revision | Expected; check "snapshot … old" |

---

## Part 11 — Independent audit: remaining problems, ranked

**High — affects whether you should rely on the predictions**
1. **No demonstrated edge.** As deployed, the system is not reliably better than Elo, and it is clearly worse than the betting market.
2. **Predictions go stale.** There is no automatic refresh. The current snapshot predates most Week 7 injury reports, and five of 14 Week 7 games have an uncertain starting QB.
3. **Backtests flatter early-week use.** They assume the actual starter is known; knowing only last week's starter costs more than half of the model's gain over Elo.
4. **Availability data is thin.** Injury reports are weekly with no timestamps and omit injured-reserve players. The injury feature adds nothing, so non-QB injuries effectively don't count.
5. **No timestamps on betting lines.** The model can't be fairly tested for the one realistic advantage: reacting before the market moves.

**Medium**
6. **Calibration weak spots:** weeks 1–4 (error 5.3% vs 1.7% later), neutral-site games, and home teams over-predicted in 2018–21.
7. **No live track record yet.** The first unseen games are this week. A meaningful live record needs at least one season.
8. **Automation is incomplete.** Results attach to archived predictions only when someone re-runs the pipeline. No scheduled task exists.
9. **Single data provider.** If nflverse changes or pauses, everything stops. Its licence terms for any non-personal use should be checked: nflverse data is generally shared for public use with attribution, but the betting lines inside it come from third parties. **Not verified** — confirm on the nflverse GitHub pages.
10. **The 28 pre-audit predictions can't be reproduced**, because their inputs weren't saved. They are kept and labelled.
11. **Fragile setup.** Very recent, pinned versions of the add-ons; saved models may not load under other versions; the first refresh downloads about 440 MB.

**Low**
12. On the Trend discovery screen, the "injury load" test labels its first half "2006–2015", but it actually covers 2013–2015. Cosmetic.
13. The "team strength" explanation is often marked uncertain. That is honest: its parts overlap too much to separate.
14. The model comparisons in the Model lab aren't adjusted for making 10 comparisons. The key "not better than Elo" result holds regardless.
15. Elo ratings start fresh in 2003 rather than 1999. This mainly affects 2005–06 training games, not test results.
16. No projected scores and no weather forecasts.
17. Dashboard layout has no automated visual tests; screens were checked by screenshot only.

**Checked and not a problem**
- **Leakage:** none found; automated tests now guard it.
- **Team identifiers:** consistent across all 12,650 team-games.
- **Rolling statistics:** match an independent recalculation.
- **Placeholder data:** none in predictions.
- **Dashboard numbers:** match the stored data (an automated test checks this).
- **Costs:** nothing costs money today. Future paid options are The Odds API (free tier, paid for history) and Bright Data (paid).

---

## Part 12 — Recommended next steps

### Priority 1 — Essential before trusting the predictions
1. **Refresh before you look.** Run the quick refresh (`--skip-backtest`) on Wednesday evening, Friday evening and Sunday morning, or let me set up a scheduled task.
   *Why:* predictions then reflect current injury and QB news.
   *Expect:* fewer stale-QB warnings. It won't change historical accuracy.
2. **Resolve QB conflicts before reading a game's number.** Check the team's announced starter, then use the matching scenario row if it differs.
   *Why:* QB is the largest factor.
   *Expect:* far fewer obviously wrong probabilities, like DAL @ PHI (model 49% Philadelphia, market 34%).
3. **Start a daily archive of injury reports, depth charts and odds now.**
   *Why:* this builds the timestamped history needed to test early-week forecasts honestly and to compare with the market at the same moment.
   *Expect:* after a season, a fair answer to "does this help before the market moves?"
4. **Keep score live.** After each week, re-run so results attach, and compare log loss with the market.
   *Why:* backtests are not a live record.
   *Expect:* within one season, real evidence of whether to trust it. Treat it as a second opinion until then.

### Priority 2 — Valuable improvements
5. **A timestamped odds feed** (The Odds API).
   *Expect:* the ability to test line movement and early-week value — the only plausible route to beating the market.
6. **Better availability data:** injured-reserve and transaction lists, and timestamped official injury reports (Bright Data could collect these where site terms allow, once you have a key).
   *Expect:* a fair test of whether non-QB injuries matter.
7. **Fix early-season and home-field calibration**, evaluated under exactly the same backtest rules. For example: let the model weigh recent seasons more, and lean more on last season's ratings in weeks 1–4.
   *Expect:* modest gains, mainly in September.
8. **Weather forecasts** (Open-Meteo, free).
   *Expect:* little or no gain for win probabilities, since even actual weather didn't help; possibly useful for totals.

### Priority 3 — Advanced, can wait
9. **Player-level impact models** beyond QBs (e.g. left tackle, top pass rusher).
10. **Projected scores and point spreads**, with their own separate testing.
11. **Opponent-adjusted efficiency**, coaching and scheme features.
12. **Hosting the dashboard and API as a live, auto-updating site.**

None of Priority 3 should come before Priority 1. The biggest gains will come from **knowing who is actually playing, and when that became known**, not from more complicated models.

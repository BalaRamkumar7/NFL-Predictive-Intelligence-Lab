## Overview
This project predicts the outcome of every NFL game before kickoff. It gives each matchup a win probability built from real play-by-play data going back to 2003. The model combines team efficiency, starting-quarterback quality, Elo ratings, and game context (rest, travel, home field), and it updates automatically several times a week during the season.

Rather than claiming to "beat Vegas," the project focuses on honest evaluation. Every model is tested chronologically, so it is only ever trained on games that happened before the ones it predicts. Each model is compared against two benchmarks: an Elo rating system and the betting market. Every live prediction is archived before kickoff and scored afterwards. This was my first end-to-end machine learning pipeline, covering data ingestion, feature engineering, model selection, backtesting, and a live dashboard.

## Final Project
<img width="1900" height="951" alt="image" src="https://github.com/user-attachments/assets/2cfa6561-37d9-498f-a2b0-881799c25f77" />


## Objectives
- Build a leak-free pipeline that turns raw NFL play-by-play data into pregame team and quarterback ratings
- Predict a win probability for every game using only information available before kickoff
- Compare a regularized logistic regression, gradient boosting (LightGBM), and a stacked ensemble against Elo and the betting market
- Evaluate models with a season-by-season walk-forward backtest, using log loss, Brier score, accuracy, and calibration
- Archive every live prediction before kickoff so the season's track record can be checked and reproduced
- Create an interactive dashboard showing weekly picks, matchup explanations, and the model's track record

## Tools
- Python (pandas, NumPy, scikit-learn, LightGBM, SciPy)
- DuckDB (SQL over the cleaned data and prediction archive)
- FastAPI (optional JSON API for predictions)
- pytest (28 tests, including leakage and reproducibility checks)
- HTML/CSS/JavaScript (self-contained dashboard)
- Git/GitHub for version control and documentation

## Dataset
All data comes from the free, public nflverse data releases, refreshed throughout the 2026 season. The dataset combines:
- Schedules and results for every game since 1999, including betting moneylines
- Play-by-play data since 2003 (about 1.2 million plays, with expected points added for every play)
- Weekly injury reports (2013+) and snap counts
- Weekly depth charts (used to flag uncertain starting quarterbacks)
- Player ID crosswalk (to follow quarterbacks across teams)

Core statistics used in modeling:
- Expected Points Added (EPA) per play, per dropback, and per designed run
- Success rate, explosive play rate, sack rate, and turnover rate
- Starting quarterback EPA per dropback
- Elo rating
- Rest days, bye weeks, travel distance, and time-zone changes

Each feature is calculated as of kickoff, using only games that had already been played, so no prediction ever sees its own result.

## Methodology
- Cleaned and validated the raw data (franchise relocations, time zones, de-vigged betting lines, and checks against an independent nflverse stats table)
- Engineered exponentially weighted team ratings that favor recent games but carry over from season to season
- Built a starting-quarterback rating that follows each QB across teams and is shrunk toward replacement level when there is little data on him
- Expressed every matchup as home-team-minus-away-team differences
- Trained several models and evaluated them with a walk-forward backtest: for each season, train on all earlier seasons, tune on the season before, then predict the test season
- Selected the production model with a fixed rule: lowest log loss, unless a simpler model is not significantly worse (tested with a bootstrap over whole weeks)
- Archived every live prediction with a snapshot of its exact inputs, so any prediction can be reproduced later
- Automated refreshes before Thursday, Friday, and Sunday games, plus a full rerun after each week ends

## Modeling Framework
### Win Probability (Production Model)
A regularized (L2) logistic regression that combines about 30 matchup differences into the home team's chance of winning.
- P(home win) = 1 / (1 + e^−(β₀ + β₁x₁ + β₂x₂ + … + βₙxₙ)), where each x is a home-minus-away feature difference
- Strong regularization (C = 0.003, chosen on held-out seasons) keeps the model from overreacting to noisy stats
### Elo Rating
A rating for each team that rises and falls with every result, adjusted for home field and margin of victory.
- Expected win probability = 1 / (1 + 10^(−(Elo_home + 48 − Elo_away) / 400))
- After each game: new rating = old rating + 20 × margin-of-victory multiplier × (result − expected)
- Ratings regress one-third of the way toward the league average between seasons
### Team Efficiency Ratings
Exponentially weighted averages of offensive and defensive EPA, success rate, and turnover/sack rates.
- Each game counts 0.92× as much as the one after it, and older seasons are down-weighted further (×0.55)
- Early-season ratings are blended toward the previous season's league average (about three games' worth of weight)
### Quarterback Rating
EPA per dropback for the expected starter, built only from games before kickoff.
- QB rating = (weighted EPA from his dropbacks + 150 × (−0.10)) / (weighted dropbacks + 150)
- A QB with few dropbacks is pulled toward replacement level (−0.10), and the pull fades as he plays more
### Confidence Tiers
Each pick is labeled Low, Medium, or High based on how much the logistic, gradient boosting, and Elo models disagree. A game drops a tier when the listed starting QB conflicts with the depth chart.

## Results (updated beginning of Week 13)
Backtest (2014 → 2026, 3,460 games, pregame data only; lower log loss is better):

| Model | Log Loss |
|---|---|
| Betting market | 0.611 |
| Logistic regression (in hindsight) | 0.624 |
| **Model as deployed** (each season using the model the selection rule picked from earlier seasons) | **0.627** |
| Elo | 0.631 |

- The deployed system beats Elo, but only narrowly: the 95% interval on the difference just excludes zero.
- The betting market remains clearly better than every model. The project makes no claim of betting profitability.
- Starting-quarterback features are the most valuable addition. Injury features beyond the QB did not improve predictions.
- Live 2026 season (Weeks 7–11, 70 games, every prediction archived before kickoff): the model picked 53 winners (75.7%) and the market picked 51, with equal log loss (0.551).

## Dashboard Highlights
- This week's games with win probabilities, the market's line, and confidence tiers
- Matchup pages that break each prediction into team strength, quarterback, special teams/turnovers, and situational factors
- Starting-QB conflict flags when the listed starter and the depth chart disagree
- Live track record showing the model vs the market, week by week
- Searchable results from 2010 onward, sortable by season and week

## Future Improvements
- Add an opponent-adjusted EPA so ratings account for strength of schedule
- Integrate multi-sportsbook odds and line movement over the week
- Add a weather forecast feed for outdoor games
- Build a projected score model alongside win probability
- Explore coaching and scheme features, plus news-based injury signals

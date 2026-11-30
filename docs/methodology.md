# Methodology & results

## Prediction timestamp
Backtest predictions are **kickoff-time** forecasts: they use every completed game before kickoff, the listed starting QB, the week's final injury report and the (unlabelled, near-closing) market line. Live predictions record their own `prediction_ts`; games more than a week out are marked *provisional*.

## Features (`features/build.py`, dictionary in `data/features/feature_dictionary.json`)
- **Elo**: 538-style, K=20, HFA 48, margin-of-victory multiplier, ⅓ regression to the mean between seasons.
- **Efficiency**: offense/defense EPA per play, per dropback, per designed run, success rate, early-down EPA, explosive rate, sack and turnover rates, third-down and red-zone rates. Each is an exponentially weighted ratio (λ=0.92 per game, ×0.55 at season boundaries) shrunk toward the **previous** season's league average with about three games of prior weight. The very first season uses a fixed generic prior (a unit test caught an earlier version that leaked same-season averages).
- **Form**: same metrics with λ=0.55 to test recency against long-run quality.
- **QB**: the starter's (completed games: the QB on the team's first dropback; upcoming games: the schedule's listed starter) EW EPA/dropback (λ=0.97) shrunk to replacement level (−0.10) with 150 dropbacks, computed from that QB's games strictly before kickoff, following him across teams; QB-vs-team-baseline and QB-change flags.
- **Matchup**: pass-offense-vs-pass-defense and rush-vs-rush interactions.
- **Situational**: home/neutral, rest differential, bye, short week, travel miles, time-zone shift, division, dome, postseason.
- **Injuries** (2013+; the 2012 snap file is empty): summed pre-game snap share (last four appearances, looking back into the previous season) of non-QB players listed Out/Doubtful (Questionable ×0.25).
- Every game row carries a `feature_snapshot_id` (hash of the row) so a stored prediction maps to its exact inputs.

## Models (`models/zoo.py`)
Home-field baseline · record + point-diff logistic · raw Elo · Elo + situational logistic · regularised logistic (all core groups) · logistic + injuries · LightGBM (shallow, tuned on the validation season, Platt-calibrated) · stacked ensemble (logistic on member logits) · market benchmark (proportional de-vig) · ensemble + market blend.

## Backtest (`evaluation/backtest.py`)
Walk-forward for test seasons 2010–2026: train on 2005…S−2, tune (C, GBM grid) and calibrate on S−1, predict S. Ensemble/blend weights for S use only out-of-sample predictions from seasons < S. Imputation and scaling live inside each fitted pipeline. Ties (≈10) are excluded. Uncertainty on model differences: bootstrap over whole season-weeks (2,000 reps). A leakage test asserts training never touches the test season.

### Results (post-audit) — 3,375 games, 2014 to 2026 week 6, identical game set for every model

| Model | Log loss | Brier | Accuracy | AUC |
|---|---|---|---|---|
| Market (de-vigged moneyline) | **0.6125** | 0.2123 | 66.0% | 0.717 |
| Ensemble + market blend | 0.6130 | 0.2126 | 66.0% | 0.717 |
| Stacked ensemble | 0.6255 | 0.2180 | 64.8% | 0.702 |
| Logistic regression (production for rest of 2026) | 0.6258 | 0.2182 | 64.6% | 0.701 |
| LightGBM | 0.6296 | 0.2194 | 65.2% | 0.696 |
| **As deployed** (rule applied to earlier seasons only) | **0.6300** | 0.2201 | 64.6% | 0.694 |
| Elo | 0.6328 | 0.2212 | 64.7% | 0.691 |
| Record + point diff | 0.6353 | 0.2224 | 63.9% | 0.688 |
| Home-field only | 0.6884 | 0.2476 | 55.1% | 0.499 |

Key comparisons (Δ log loss, 95% week-block bootstrap CI):
- **As deployed − Elo: −0.0028 [−0.0065, +0.0010]: not significant.** This is the honest track record.
- Logistic − Elo: −0.0070 [−0.0127, −0.0015], but the logistic model was selected with hindsight on this window.
- As deployed − Market: +0.0175 [+0.0113, +0.0237]; Blend − Market: +0.0005 [−0.0008, +0.0017]. The model adds nothing to the market.
- Ensemble − Logistic: −0.0002 [−0.0021, +0.0016]; LightGBM − Logistic: +0.0038 [−0.0006, +0.0083].
- Logistic + injuries − Logistic (2015+): +0.0013 [−0.0017, +0.0047].

Ablations (Δ log loss when removed; + = group helps; corrected 2026-10-23, every variant now uses the same tuned C and the same train+validation refit as the full model): QB +0.0058 [+0.0030, +0.0087], the only group that clearly adds value on its own. Elo +0.0008 [−0.0001, +0.0017] and efficiency, results, form, special teams/turnovers are each redundant given the rest (CIs include 0). Weather oracle +0.0003 [−0.0004, +0.0009]: no value. Market as a feature −0.0060 [−0.0086, −0.0035].

**Information-set sensitivity:** using last game's starter instead of the first-snap starter costs +0.0044 [+0.0022, +0.0067] (corrected 2026-10-23; first reported as +0.0067). Early-week forecasts are therefore materially weaker than kickoff-time backtests.

Calibration: logistic recalibration slope 1.015 ± 0.10; by favourite band within 2.2pp; home teams over-predicted in 2018–21 (intercept −0.18).

## Trend discovery (`analysis/trends.py`)
20 pre-specified hypotheses, offset logistic regression against the market (or Elo), week-block bootstrap CIs, Benjamini–Hochberg FDR, sign persistence across 2006–15 vs 2016+, and out-of-sample Δ log loss.
- **Robust predictive signals vs Elo**: starting-QB rating (+4.4pp per SD, q<0.001), rest advantage (+1.7pp per SD, q=0.05). Both are already in the model.
- **Supported association**: home-field edge beyond team strength is about 3.6pp smaller since 2020 (q=0.05).
- **Nothing beats the market** after FDR correction: bye weeks, short weeks, west-to-east early games, prime time, divisional favourites, favourite–longshot bias, turnover "luck", hot form, Elo–market disagreement, injury load, long travel, dome teams in the cold.

## Live predictions (`backend/predict.py`)
Production logistic refit on all completed games; Elo, LightGBM and ensemble shown alongside. Estimation range: 5th–95th percentile across 40 week-block bootstrap refits (parameter uncertainty only, not outcome uncertainty). Confidence label: backtest quantiles of model disagreement (High ≤ median, Medium ≤ 75th percentile), one tier lower for a schedule/depth-chart QB conflict, provisional games capped at Medium; backtest log loss by tier 0.607 / 0.628 / 0.662. Explanations: four blocks (team strength, QB, special teams/turnovers, situational), each the probability change when the block is held at the training-average game, with a 5–95% bootstrap range. Scenarios: depth-chart backup QB in for the listed starter, neutral site, equal rest — each re-scored by the production model and labelled as a simulation.

## Retraining policy
New data refreshes features and refits the promoted model's coefficients at every prediction run (same specification). The specification, hyperparameter grid and promotion choice change only after a full backtest (`scripts/run_pipeline.py` without `--skip-backtest`), and a new model is promoted only by the rule in `select_production` (lowest log loss unless a simpler model is statistically indistinguishable). Each version (spec hash + training-data hash) is stored in `models/registry/<version>/`; the feature rows behind every prediction are appended to `data/archive/feature_snapshots.parquet`, and `python -m backend.reproduce` re-derives each archived probability. The promotion rule is also applied season by season to earlier seasons only, producing the "as deployed" track record.

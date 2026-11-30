"""Reproducible Elo ratings (FiveThirtyEight-style with margin-of-victory multiplier).

Ratings entering game i depend only on games completed before game i's kickoff.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class EloParams:
    k: float = 20.0
    hfa: float = 48.0           # Elo points for home field (0 for neutral sites)
    revert: float = 1 / 3       # fraction regressed to mean between seasons
    mov: bool = True
    mean: float = 1505.0


def expected(diff: float) -> float:
    """P(win) for a team with Elo advantage `diff` (incl. HFA)."""
    return 1.0 / (1.0 + 10 ** (-diff / 400.0))


def mov_multiplier(margin: float, elo_diff_winner: float) -> float:
    """538 margin-of-victory multiplier; dampens autocorrelation for favourites."""
    return math.log(abs(margin) + 1.0) * (2.2 / (elo_diff_winner * 0.001 + 2.2))


def update(r_home: float, r_away: float, result: float, neutral: bool, p: EloParams) -> tuple[float, float, float]:
    """Return (new_home, new_away, pregame_home_prob). result = home_score - away_score."""
    hfa = 0.0 if neutral else p.hfa
    diff = r_home + hfa - r_away
    e = expected(diff)
    s = 1.0 if result > 0 else 0.0 if result < 0 else 0.5
    mult = 1.0
    if p.mov and result != 0:
        winner_diff = diff if result > 0 else -diff
        mult = mov_multiplier(result, winner_diff)
    delta = p.k * mult * (s - e)
    return r_home + delta, r_away - delta, e


def run_elo(games: pd.DataFrame, p: EloParams = EloParams()) -> pd.DataFrame:
    """games: sorted by kickoff, columns game_id, season, home_fr, away_fr, result, neutral.

    Returns per-game pregame ratings and home win probability. Future (unplayed) games get
    ratings as of the latest completed game but do not update anything.
    """
    ratings: dict[str, float] = {}
    last_season: dict[str, int] = {}
    out = np.empty((len(games), 3))
    for i, row in enumerate(games.itertuples(index=False)):
        for t in (row.home_fr, row.away_fr):
            r = ratings.get(t, p.mean)
            if t in last_season and last_season[t] != row.season:
                r = r + p.revert * (p.mean - r)
            ratings[t] = r
            last_season[t] = row.season
        rh, ra = ratings[row.home_fr], ratings[row.away_fr]
        hfa = 0.0 if row.neutral else p.hfa
        out[i] = (rh, ra, expected(rh + hfa - ra))
        if not (isinstance(row.result, float) and math.isnan(row.result)) and row.result is not None:
            nh, na, _ = update(rh, ra, row.result, bool(row.neutral), p)
            ratings[row.home_fr], ratings[row.away_fr] = nh, na
    return pd.DataFrame({"game_id": games.game_id.values, "elo_home": out[:, 0], "elo_away": out[:, 1],
                         "p_home_elo": out[:, 2]})

"""Pregame feature engineering.

Every feature for game g uses only information from games that kicked off before g
(plus pregame-known schedule facts: venue, rest, roof, listed starting QB, the market line
and the injury report for that week). The per-team loops below make this structural:
state is read *before* the current game is folded in.

Outputs
  data/features/game_features.parquet  one row per game (home/away/diff columns)
  data/features/team_week.parquet      one row per team-game with pregame + postgame ratings (for UI)
  data/features/feature_dictionary.json
"""
from __future__ import annotations

import hashlib
import json
import logging

import numpy as np
import pandas as pd

from models.elo import EloParams, run_elo
from pipelines.ingest import ROOT
from pipelines.teams import TEAMS, haversine_miles, tz_shift

CLEAN = ROOT / "data" / "clean"
FEAT = ROOT / "data" / "features"
log = logging.getLogger("features")

# (feature name, numerator column, denominator column) — rate metrics from team_game
RATE_METRICS = [
    ("off_epa", "off_epa", "off_plays"), ("off_sr", "off_succ", "off_plays"),
    ("off_pass_epa", "off_db_epa", "off_db"), ("off_rush_epa", "off_ru_epa", "off_ru"),
    ("off_early_epa", "off_early_epa", "off_early"), ("off_expl", "off_expl", "off_plays"),
    ("off_sack_rate", "off_sacks", "off_db"), ("off_to_rate", "off_to", "off_plays"),
    ("off_3d", "off_td3c", "off_3d_att"), ("off_rz_td", "off_rz_td", "off_rz_plays"),
    ("def_epa", "def_epa", "def_plays"), ("def_sr", "def_succ", "def_plays"),
    ("def_pass_epa", "def_db_epa", "def_db"), ("def_rush_epa", "def_ru_epa", "def_ru"),
    ("def_expl", "def_expl", "def_plays"), ("def_sack_rate", "def_sacks", "def_db"),
    ("def_to_rate", "def_to", "def_plays"), ("def_3d", "def_td3c", "def_3d_att"),
]
# per-game metrics (denominator = 1 game)
GAME_METRICS = ["pts_for", "pts_against", "pt_diff", "st_epa", "pen_yds", "to_margin", "win"]

# Generic league-level prior used only for the very first season in the data (no previous season to
# learn from). Using that season's own average would leak future games into early-season features.
_side = {"epa": 0.0, "sr": 0.45, "pass_epa": 0.05, "rush_epa": -0.10, "early_epa": 0.0, "expl": 0.08,
         "sack_rate": 0.065, "to_rate": 0.025, "3d": 0.39, "rz_td": 0.20}
NEUTRAL_PRIOR = {**{f"off_{k}": v for k, v in _side.items()}, **{f"def_{k}": v for k, v in _side.items()},
                 "pts_for": 21.0, "pts_against": 21.0, "pt_diff": 0.0, "st_epa": 0.0, "pen_yds": 50.0,
                 "to_margin": 0.0, "win": 0.5, "_off_plays": 62.0}

OUTCOME_COLS = ["home_win", "result", "total", "temp", "wind"]   # never part of a pregame snapshot

LONG = dict(lam=0.92, season_decay=0.55, prior_games=3.0)    # team quality
SHORT = dict(lam=0.55, season_decay=0.25, prior_games=1.0)   # recent form


def team_sequences(games: pd.DataFrame, tg: pd.DataFrame) -> pd.DataFrame:
    """Long table: one row per (game, team) in kickoff order with that game's stats (NaN if unplayed)."""
    base = games[["game_id", "season", "week", "kickoff_utc", "home_fr", "away_fr", "home_score", "away_score",
                  "completed", "postseason"]]
    h = base.rename(columns={"home_fr": "team", "away_fr": "opp", "home_score": "pts_for", "away_score": "pts_against"})
    a = base.rename(columns={"away_fr": "team", "home_fr": "opp", "away_score": "pts_for", "home_score": "pts_against"})
    h["is_home"], a["is_home"] = 1, 0
    s = pd.concat([h, a], ignore_index=True)
    tg = tg.copy()
    tg["off_to"] = tg.off_ints + tg.off_fum
    tg["def_to"] = tg.def_ints + tg.def_fum
    tg["off_3d_att"] = tg.off_td3c + tg.off_td3f
    tg["def_3d_att"] = tg.def_td3c + tg.def_td3f
    s = s.merge(tg.drop(columns=["season"]), on=["game_id", "team"], how="left")
    s["pt_diff"] = s.pts_for - s.pts_against
    s["to_margin"] = s.def_to - s.off_to
    s["win"] = np.where(s.pt_diff > 0, 1.0, np.where(s.pt_diff < 0, 0.0, 0.5))
    s.loc[~s.completed, ["win", "pt_diff"]] = np.nan
    return s.sort_values(["team", "kickoff_utc", "game_id"]).reset_index(drop=True)


def _league_priors(seq: pd.DataFrame) -> dict[int, dict[str, float]]:
    """League-average value of each metric in the *previous* season (leak-free prior)."""
    done = seq[seq.completed & seq.off_plays.notna()]
    pri = {}
    for season, d in done.groupby("season"):
        v = {f: d[n].sum() / d[den].sum() for f, n, den in RATE_METRICS}
        v.update({m: d[m].mean() for m in GAME_METRICS})
        v["_off_plays"] = d.off_plays.mean()
        pri[season + 1] = v
    return pri


def decayed_state(seq: pd.DataFrame, lam: float, season_decay: float, prior_games: float) -> pd.DataFrame:
    """Exponentially-weighted pregame estimates with shrinkage to the league prior.

    rate_i = (sum_j w_j num_j + P*mu) / (sum_j w_j den_j + P), j over the team's games *before* i,
    w decays by `lam` per game and by `season_decay` at each season boundary.
    """
    priors = _league_priors(seq)
    cols = {f: (n, d) for f, n, d in RATE_METRICS}
    out = {f: np.full(len(seq), np.nan) for f in list(cols) + GAME_METRICS}
    out["n_prior_games"] = np.zeros(len(seq))
    for team, idx in seq.groupby("team").indices.items():
        sub = seq.iloc[idx]
        acc_num = {f: 0.0 for f in cols}
        acc_den = {f: 0.0 for f in cols}
        acc_g = {m: 0.0 for m in GAME_METRICS}
        acc_w = 0.0
        n_games = 0.0
        prev_season = None
        for k, row in enumerate(sub.itertuples(index=False)):
            i = idx[k]
            if prev_season is not None and row.season != prev_season:
                f_ = season_decay
                acc_num = {f: v * f_ for f, v in acc_num.items()}
                acc_den = {f: v * f_ for f, v in acc_den.items()}
                acc_g = {m: v * f_ for m, v in acc_g.items()}
                acc_w *= f_
                n_games *= f_
            prev_season = row.season
            pr = priors.get(row.season, NEUTRAL_PRIOR)   # first season: fixed generic prior, never same-season data
            P_plays = prior_games * pr["_off_plays"]
            # ---- read pregame state (before folding in this game) ----
            for f, (n, d) in cols.items():
                # denominators differ (plays vs dropbacks); scale prior by league share of that denominator
                scale = 1.0 if d in ("off_plays", "def_plays") else 0.5
                P = P_plays * scale if d not in ("off_3d_att", "def_3d_att", "off_rz_plays") else prior_games * 6
                out[f][i] = (acc_num[f] + P * pr[f]) / (acc_den[f] + P)
            for m in GAME_METRICS:
                out[m][i] = (acc_g[m] + prior_games * pr[m]) / (acc_w + prior_games)
            out["n_prior_games"][i] = n_games
            # ---- fold in this game if played ----
            if row.completed and not np.isnan(row.off_plays):
                for f, (n, d) in cols.items():
                    acc_num[f] = acc_num[f] * lam + getattr(row, n)
                    acc_den[f] = acc_den[f] * lam + getattr(row, d)
                for m in GAME_METRICS:
                    acc_g[m] = acc_g[m] * lam + getattr(row, m)
                acc_w = acc_w * lam + 1.0
                n_games = n_games * lam + 1.0
    return pd.DataFrame(out, index=seq.index)


def rolling_raw(seq: pd.DataFrame, windows=(3, 5, 8)) -> pd.DataFrame:
    """Plain trailing means over the previous N *played* games (display + form features).

    Computed on played games only and then carried forward, so an unplayed game in between
    (e.g. this week's game when looking at next week) does not shrink the window (audit fix).
    """
    played = seq[seq.completed & seq.off_plays.notna()]
    res = pd.DataFrame(index=played.index)
    g = played.groupby("team")
    for w in windows:
        for m in ["pt_diff", "win"]:
            res[f"{m}_last{w}"] = g[m].transform(lambda s: s.rolling(w, min_periods=1).mean())
        for side in ("off", "def"):
            num = g[f"{side}_epa"].transform(lambda s: s.rolling(w, min_periods=1).sum())
            den = g[f"{side}_plays"].transform(lambda s: s.rolling(w, min_periods=1).sum())
            res[f"{side}_epa_last{w}"] = num / den
    # value *after* each played game; shift to make it the pregame value of the team's next game
    out = res.reindex(seq.index)
    out = out.groupby(seq.team).transform(lambda s: s.shift(1).ffill())
    cur = seq.groupby(["team", "season"])
    out["season_wins"] = cur["win"].transform(lambda s: s.shift(1).fillna(0).cumsum())
    out["season_games"] = cur["win"].transform(lambda s: s.shift(1).notna().cumsum())
    out["season_pd"] = cur["pt_diff"].transform(lambda s: s.shift(1).fillna(0).cumsum())
    return out


def qb_features(games: pd.DataFrame, qg: pd.DataFrame) -> pd.DataFrame:
    """Starting-QB quality (leak-free) for each game side.

    qb_rating = EW mean of the QB's EPA per dropback over his prior games, shrunk toward a
    replacement-level prior (-0.10 EPA/db) with 150 dropbacks of weight.
    """
    REPL, P, LAM = -0.10, 150.0, 0.97
    qg = qg.merge(games[["game_id", "kickoff_utc"]], on="game_id").sort_values("kickoff_utc")
    # per-QB timeline: state[k] = (rating, dropbacks) after his first k games
    timeline: dict[str, tuple[np.ndarray, list[tuple[float, float]]]] = {}
    for qb, d in qg.groupby("qb_id"):
        num = den = 0.0
        states = [((num + P * REPL) / (den + P), den)]
        for row in d.itertuples(index=False):
            num = num * LAM + row.qb_epa
            den = den * LAM + row.db
            states.append(((num + P * REPL) / (den + P), den))
        timeline[qb] = (d.kickoff_utc.values.astype("datetime64[ns]"), states)

    def state_at(qb, ko) -> tuple[float, float]:
        if not isinstance(qb, str):
            return (np.nan, np.nan)
        if qb not in timeline:
            return (REPL, 0.0)                       # no NFL dropbacks yet: replacement level
        times, states = timeline[qb]
        k = int(np.searchsorted(times, np.datetime64(ko.tz_convert(None), "ns"), side="left"))  # games strictly before
        return states[k]

    out = []
    for side in ("home", "away"):
        arr = np.array([state_at(q, ko) for q, ko in zip(games[f"{side}_qb_id"], games.kickoff_utc)], dtype=float)
        out.append(pd.DataFrame({f"{side}_qb_rating": arr[:, 0], f"{side}_qb_exp": np.log1p(arr[:, 1])}))
    res = pd.concat(out, axis=1)
    res.insert(0, "game_id", games.game_id.values)
    return res


def qb_rating_now(qg: pd.DataFrame, games: pd.DataFrame, qb_ids: list[str], asof) -> dict[str, float]:
    """Ratings for arbitrary QBs as of a timestamp (used for backup-QB scenarios)."""
    REPL, P, LAM = -0.10, 150.0, 0.97
    qg = qg.merge(games[["game_id", "kickoff_utc"]], on="game_id")
    qg = qg[qg.kickoff_utc < asof].sort_values("kickoff_utc")
    res = {}
    for qb in qb_ids:
        num = den = 0.0
        for row in qg[qg.qb_id == qb].itertuples(index=False):
            num = num * LAM + row.qb_epa
            den = den * LAM + row.db
        res[qb] = (num + P * REPL) / (den + P)
    return res


def qb_change_flags(games: pd.DataFrame) -> pd.DataFrame:
    """1 if a team's listed starting QB differs from its previous game's starter."""
    rows = []
    for side in ("home", "away"):
        rows.append(pd.DataFrame({"game_id": games.game_id, "kickoff_utc": games.kickoff_utc, "side": side,
                                  "team": games[f"{side}_fr"], "qb": games[f"{side}_qb_id"]}))
    s = pd.concat(rows).sort_values(["team", "kickoff_utc"])
    s["qb_change"] = (s.groupby("team").qb.shift(1) != s.qb).astype(float)
    s.loc[s.qb.isna(), "qb_change"] = np.nan
    p = s.pivot(index="game_id", columns="side", values="qb_change")
    return p.rename(columns={"home": "home_qb_change", "away": "away_qb_change"})


def injury_features(inj: pd.DataFrame) -> pd.DataFrame:
    """Snap-share-weighted availability loss from the weekly injury report (non-QB players).

    Out/Doubtful count fully; Questionable counts 0.25 (Questionable players mostly play).
    Units: summed pre-game snap share (1.0 ≈ one every-down starter).
    """
    w = inj.report_status.map({"Out": 1.0, "Doubtful": 1.0, "Questionable": 0.25}).fillna(0.0)
    inj = inj.assign(w=w)
    inj = inj[(inj.w > 0) & (inj.position != "QB")]
    inj = inj.assign(off_lost=inj.w * inj.offense_pct, def_lost=inj.w * inj.defense_pct)
    return inj.groupby(["season", "week", "team"], as_index=False)[["off_lost", "def_lost"]].sum()


def compute(games: pd.DataFrame, tg: pd.DataFrame, qg: pd.DataFrame, inj: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pure function: clean tables in -> (game features, team-week table) out. No I/O."""
    first_pbp = int(tg.season.min())
    games = games[games.season >= first_pbp].reset_index(drop=True)

    seq = team_sequences(games, tg)
    long_ = decayed_state(seq, **LONG)
    short_ = decayed_state(seq, **SHORT)[["off_epa", "def_epa", "pt_diff", "off_pass_epa", "def_pass_epa"]].add_suffix("_form")
    roll = rolling_raw(seq)
    tw = pd.concat([seq[["game_id", "team", "opp", "season", "week", "kickoff_utc", "is_home", "completed",
                         "pts_for", "pts_against", "off_epa", "off_plays", "def_epa", "def_plays", "win"]]
                    .rename(columns={"off_epa": "g_off_epa_sum", "def_epa": "g_def_epa_sum", "win": "g_win"}),
                    long_.add_prefix("r_"), short_.add_prefix("r_"), roll.add_prefix("r_")], axis=1)

    # pivot team-level pregame state onto games
    state = pd.concat([seq[["game_id", "team"]], long_.rename(columns={"win": "ewin"}), short_, roll], axis=1)
    feats = games[["game_id", "season", "week", "game_type", "kickoff_utc", "home_fr", "away_fr", "home_team",
                   "away_team", "completed", "home_win", "result", "neutral", "postseason", "div_game", "roof",
                   "home_rest", "away_rest", "temp", "wind", "p_home_mkt", "spread_line", "total_line", "total",
                   "home_qb_name", "away_qb_name", "home_qb_id", "away_qb_id", "home_coach", "away_coach",
                   "stadium", "home_moneyline", "away_moneyline", "overround"]].copy()
    for side in ("home", "away"):
        st = state.rename(columns={"team": f"{side}_fr"}).set_index(["game_id", f"{side}_fr"])
        st.columns = [f"{side}_{c}" for c in st.columns]
        feats = feats.merge(st, left_on=["game_id", f"{side}_fr"], right_index=True, how="left")

    elo = run_elo(games[["game_id", "season", "home_fr", "away_fr", "result", "neutral"]], EloParams())
    feats = feats.merge(elo, on="game_id", how="left")
    feats = feats.merge(qb_features(games, qg), on="game_id", how="left")
    # Information-set sensitivity (audit): what an early-week forecaster knows is the team's *previous*
    # starter, not who will take the first snap. Same rating method, previous game's starter.
    prev = games.copy()
    for side in ("home", "away"):
        long = pd.concat([games[["game_id", "kickoff_utc", "home_fr", "home_qb_id"]].set_axis(["game_id", "ko", "team", "qb"], axis=1),
                          games[["game_id", "kickoff_utc", "away_fr", "away_qb_id"]].set_axis(["game_id", "ko", "team", "qb"], axis=1)])
        long = long.sort_values(["team", "ko"])
        long["prev_qb"] = long.groupby("team").qb.shift(1)
        prev[f"{side}_qb_id"] = games[["game_id", f"{side}_fr"]].merge(
            long[["game_id", "team", "prev_qb"]], left_on=["game_id", f"{side}_fr"], right_on=["game_id", "team"], how="left").prev_qb.values
    pq_ = qb_features(prev, qg)[["game_id", "home_qb_rating", "away_qb_rating"]]
    feats = feats.merge(pq_.rename(columns={"home_qb_rating": "home_qb_rating_prevstart",
                                            "away_qb_rating": "away_qb_rating_prevstart"}), on="game_id", how="left")
    feats = feats.merge(qb_change_flags(games), left_on="game_id", right_index=True, how="left")

    ij = injury_features(inj)
    for side in ("home", "away"):
        feats = feats.merge(ij.rename(columns={"team": f"{side}_fr", "off_lost": f"{side}_inj_off",
                                               "def_lost": f"{side}_inj_def"}),
                            on=["season", "week", f"{side}_fr"], how="left")
    # a team-week counts as "reported" if it has any row (incl. practice-only rows) in the feed;
    # reported but nobody listed => 0 lost; not reported (yet) => NaN, never assumed healthy
    reported = inj[["season", "week", "team"]].drop_duplicates().assign(_rep=1)
    for side in ("home", "away"):
        feats = feats.merge(reported.rename(columns={"team": f"{side}_fr", "_rep": f"{side}_inj_reported"}),
                            on=["season", "week", f"{side}_fr"], how="left")
        feats[f"{side}_inj_reported"] = feats[f"{side}_inj_reported"].fillna(0).astype(int)
        for c in (f"{side}_inj_off", f"{side}_inj_def"):
            feats.loc[(feats[f"{side}_inj_reported"] == 1) & feats[c].isna(), c] = 0.0

    # situational
    feats["home"] = 1 - feats.neutral
    feats["rest_diff"] = (feats.home_rest - feats.away_rest).clip(-7, 7)
    feats["home_bye"] = (feats.home_rest >= 12).astype(int)
    feats["away_bye"] = (feats.away_rest >= 12).astype(int)
    feats["home_short"] = (feats.home_rest <= 5).astype(int)
    feats["away_short"] = (feats.away_rest <= 5).astype(int)
    feats["travel_miles"] = [np.nan if n else haversine_miles(a, h) for a, h, n in
                             zip(feats.away_team, feats.home_team, feats.neutral)]
    feats["tz_shift"] = [np.nan if n else tz_shift(a, h, k) for a, h, n, k in
                         zip(feats.away_team, feats.home_team, feats.neutral, feats.kickoff_utc)]
    feats["dome"] = feats.roof.isin(["dome", "closed"]).astype(int)
    # diffs (home minus away; for defense lower EPA is better so diff is away-home to keep "+ = good for home")
    for m in ["off_epa", "off_sr", "off_pass_epa", "off_rush_epa", "off_early_epa", "off_expl", "off_3d", "off_rz_td",
              "pt_diff", "st_epa", "ewin", "off_epa_form", "pt_diff_form", "qb_rating", "qb_exp"]:
        feats[f"d_{m}"] = feats[f"home_{m}"] - feats[f"away_{m}"]
    for m in ["def_epa", "def_sr", "def_pass_epa", "def_rush_epa", "def_expl", "def_epa_form", "off_sack_rate",
              "off_to_rate", "inj_off", "inj_def"]:
        feats[f"d_{m}"] = feats[f"away_{m}"] - feats[f"home_{m}"]
    for m in ["def_sack_rate", "def_to_rate", "def_3d"]:
        sign = 1 if m != "def_3d" else -1
        feats[f"d_{m}"] = sign * (feats[f"home_{m}"] - feats[f"away_{m}"])
    # matchup interactions: home pass offense vs away pass defense, and vice versa
    feats["m_pass_home"] = feats.home_off_pass_epa + feats.away_def_pass_epa
    feats["m_pass_away"] = feats.away_off_pass_epa + feats.home_def_pass_epa
    feats["m_rush_home"] = feats.home_off_rush_epa + feats.away_def_rush_epa
    feats["m_rush_away"] = feats.away_off_rush_epa + feats.home_def_rush_epa
    feats["d_m_pass"] = feats.m_pass_home - feats.m_pass_away
    feats["d_m_rush"] = feats.m_rush_home - feats.m_rush_away
    feats["d_net_epa"] = (feats.home_off_epa - feats.home_def_epa) - (feats.away_off_epa - feats.away_def_epa)
    feats["d_qb_vs_team"] = (feats.home_qb_rating - feats.home_off_pass_epa) - (feats.away_qb_rating - feats.away_off_pass_epa)
    feats["d_qb_change"] = feats.away_qb_change.fillna(0) - feats.home_qb_change.fillna(0)
    feats["d_qb_rating_prevstart"] = feats.home_qb_rating_prevstart - feats.away_qb_rating_prevstart
    feats["d_qb_vs_team_prevstart"] = (feats.home_qb_rating_prevstart - feats.home_off_pass_epa) - \
                                      (feats.away_qb_rating_prevstart - feats.away_off_pass_epa)
    feats["elo_diff"] = feats.elo_home - feats.elo_away
    feats["d_season_wpct"] = (feats.home_season_wins / feats.home_season_games.replace(0, np.nan)).fillna(0.5) - \
                             (feats.away_season_wins / feats.away_season_games.replace(0, np.nan)).fillna(0.5)
    feats["mkt_logit"] = np.log(feats.p_home_mkt / (1 - feats.p_home_mkt))

    # snapshot id: hash of the feature row — lets a stored prediction be tied to its exact inputs
    inputs = feats.select_dtypes("number").drop(columns=[c for c in OUTCOME_COLS if c in feats], errors="ignore")
    arr = np.nan_to_num(inputs.round(6).to_numpy(dtype=float), nan=-999999.0)
    feats["feature_snapshot_id"] = [hashlib.sha1(g.encode() + r.tobytes()).hexdigest()[:12] for g, r in zip(feats.game_id, arr)]
    return feats, tw


def build() -> dict:
    FEAT.mkdir(parents=True, exist_ok=True)
    feats, tw = compute(pd.read_parquet(CLEAN / "games.parquet"), pd.read_parquet(CLEAN / "team_game.parquet"),
                        pd.read_parquet(CLEAN / "qb_game.parquet"), pd.read_parquet(CLEAN / "injuries.parquet"))
    tw.to_parquet(FEAT / "team_week.parquet", index=False)
    feats.to_parquet(FEAT / "game_features.parquet", index=False)
    write_dictionary()
    return {"games": len(feats), "seasons": [int(feats.season.min()), int(feats.season.max())],
            "n_features": feats.shape[1]}


FEATURE_DOC = {
    "elo_diff": ("Elo(home) − Elo(away) entering the game; K=20, MOV multiplier, 1/3 regression between seasons", "schedule results", "after every game"),
    "d_off_epa / d_def_epa": ("Opponent-unadjusted EPA/play, exponentially weighted (λ=0.92/game, ×0.55 at season boundary) and shrunk toward previous-season league mean with ≈3 games of prior weight. Defense diff sign-flipped so + favours home.", "nflverse PBP", "after every game"),
    "d_net_epa": ("(off EPA − def EPA) home minus away — single best summary of team efficiency", "nflverse PBP", "after every game"),
    "d_off_pass_epa / d_off_rush_epa": ("EPA per dropback / per designed run, same weighting", "nflverse PBP", "after every game"),
    "d_m_pass / d_m_rush": ("Matchup: (home pass O EPA + away pass D EPA allowed) − (away pass O + home pass D)", "nflverse PBP", "after every game"),
    "d_off_sr, d_def_sr": ("Success rate (EPA>0) per play", "nflverse PBP", "after every game"),
    "d_off_epa_form / d_def_epa_form / d_pt_diff_form": ("Short-memory form (λ=0.55/game) — tests whether recent form adds to long-run quality", "nflverse PBP", "after every game"),
    "d_pt_diff": ("EW point differential per game", "schedule results", "after every game"),
    "d_st_epa": ("Special-teams EPA per game (kicking + return units)", "nflverse PBP", "after every game"),
    "d_off_to_rate / d_def_to_rate": ("Giveaway / takeaway rate per play (expected to be noisy, tested anyway)", "nflverse PBP", "after every game"),
    "d_qb_rating": ("Listed starting QB's EW EPA/dropback (λ=0.97/game), shrunk to replacement level (−0.10) with 150 dropbacks prior; follows the QB across teams", "nflverse PBP + schedule starting QB", "after every game / when starter announced"),
    "d_qb_vs_team": ("Starting QB rating minus the team's recent pass EPA — captures QB swaps/injuries", "derived", "as above"),
    "d_qb_change": ("Starter differs from previous game's starter (away − home)", "schedule", "weekly"),
    "d_inj_off / d_inj_def": ("Sum of pre-game snap share of non-QB players listed Out/Doubtful (Questionable ×0.25). Final weekly report; exact publication timestamps not in feed. 2012+ only.", "nflverse injuries + snap counts", "Wed–Sat in season"),
    "home": ("1 unless neutral site", "schedule", "static"),
    "rest_diff": ("Home rest days − away rest days, clipped ±7", "schedule", "static"),
    "home_bye / away_bye / *_short": ("Coming off bye (≥12 days rest) / short week (≤5 days)", "schedule", "static"),
    "travel_miles / tz_shift": ("Away team's home-stadium → venue distance; hours of eastward clock shift", "schedule + stadium coords", "static"),
    "div_game, dome, postseason": ("Divisional game; dome/closed roof; playoff game", "schedule", "static"),
    "mkt_logit (benchmark only)": ("logit of de-vigged moneyline probability. nflverse line snapshot has no timestamp — treated as a near-kickoff line", "nflverse schedule lines", "unknown cadence"),
    "temp, wind (oracle ablation only)": ("Actual game-time weather; NOT a legal pregame feature — used only to measure the ceiling of a weather forecast feature", "nflverse schedule", "post-hoc"),
}


def write_dictionary() -> None:
    (FEAT / "feature_dictionary.json").write_text(json.dumps(
        [{"feature": k, "definition": v[0], "source": v[1], "update": v[2]} for k, v in FEATURE_DOC.items()], indent=1))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print(build())

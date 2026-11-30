"""Raw -> clean. Builds validated, normalized tables in data/clean/.

games.parquet      one row per game (all seasons in schedule), franchise ids, kickoff UTC, market probs
team_game.parquet  one row per (game, team): offensive + defensive play-by-play aggregates
qb_game.parquet    one row per (game, team, QB): dropbacks and EPA
injuries.parquet   weekly injury report rows with franchise ids and pre-game snap share
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from pipelines.ingest import ROOT, latest_path, load_config
from pipelines.teams import TEAMS, franchise

CLEAN = ROOT / "data" / "clean"
log = logging.getLogger("clean")

GAME_REQUIRED = ["game_id", "season", "game_type", "week", "gameday", "gametime", "away_team", "home_team",
                 "away_score", "home_score", "location", "result", "away_rest", "home_rest", "div_game",
                 "roof", "spread_line", "away_moneyline", "home_moneyline", "home_qb_id", "away_qb_id"]


class SchemaError(ValueError):
    pass


def require_columns(df: pd.DataFrame, cols: list[str], name: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise SchemaError(f"{name}: missing columns {missing}")


def american_to_prob(ml: pd.Series | float) -> pd.Series | float:
    """Raw implied probability (includes vig) from American odds."""
    ml = pd.to_numeric(ml, errors="coerce") if isinstance(ml, pd.Series) else ml
    return np.where(ml < 0, -ml / (-ml + 100.0), 100.0 / (ml + 100.0)) if isinstance(ml, pd.Series) else (
        -ml / (-ml + 100.0) if ml < 0 else 100.0 / (ml + 100.0))


def devig(p_home_raw, p_away_raw):
    """Multiplicative (proportional) margin removal; returns home no-vig probability and overround."""
    tot = p_home_raw + p_away_raw
    return p_home_raw / tot, tot - 1.0


def clean_games() -> pd.DataFrame:
    g = pd.read_csv(latest_path("nflverse_schedules", "games.csv"))
    require_columns(g, GAME_REQUIRED, "games.csv")
    if g.game_id.duplicated().any():
        raise SchemaError("duplicate game_id in schedule")
    g["home_fr"] = g.home_team.map(franchise)
    g["away_fr"] = g.away_team.map(franchise)
    unknown = set(g.home_team) | set(g.away_team)
    unknown -= set(TEAMS)
    if unknown:
        raise SchemaError(f"unknown team codes {unknown}")
    ko = pd.to_datetime(g.gameday + " " + g.gametime, errors="coerce")
    g["kickoff_utc"] = ko.dt.tz_localize("America/New_York", ambiguous="NaT", nonexistent="shift_forward").dt.tz_convert("UTC")
    g["completed"] = g.result.notna()
    g["home_win"] = np.where(g.result > 0, 1.0, np.where(g.result < 0, 0.0, np.where(g.result == 0, 0.5, np.nan)))
    g["neutral"] = (g.location == "Neutral").astype(int)
    g["postseason"] = (g.game_type != "REG").astype(int)
    ph, pa = american_to_prob(g.home_moneyline), american_to_prob(g.away_moneyline)
    g["p_home_mkt"], g["overround"] = devig(ph, pa)
    # sanity checks (fail loudly instead of silently accepting garbage)
    done = g[g.completed]
    bad = done[(done.home_score < 0) | (done.away_score < 0) | ((done.home_score - done.away_score) != done.result)]
    if len(bad):
        raise SchemaError(f"{len(bad)} games with inconsistent scores")
    ok_mkt = g.p_home_mkt.dropna()
    if not ok_mkt.between(0.01, 0.99).all():
        raise SchemaError("market probabilities out of range")
    keep = GAME_REQUIRED + ["weekday", "overtime", "total", "total_line", "surface", "temp", "wind", "home_coach",
                            "away_coach", "home_qb_name", "away_qb_name", "stadium", "stadium_id", "home_fr", "away_fr",
                            "kickoff_utc", "completed", "home_win", "neutral", "postseason", "p_home_mkt", "overround"]
    return g[keep].sort_values(["kickoff_utc", "game_id"]).reset_index(drop=True)


PBP_COLS = ["game_id", "play_id", "season", "week", "posteam", "defteam", "play_type", "epa", "success", "pass", "rush",
            "qb_dropback", "sack", "interception", "fumble_lost", "yards_gained", "down", "yardline_100",
            "special_teams_play", "id", "qb_epa", "cpoe", "touchdown", "td_team", "third_down_converted",
            "third_down_failed", "penalty", "penalty_team", "penalty_yards", "two_point_attempt"]


def _agg_side(p: pd.DataFrame, side: str) -> pd.DataFrame:
    """Aggregate scrimmage plays by `side` (posteam=offense, defteam=defense)."""
    dropback = p.qb_dropback == 1
    rush = (p.rush == 1) & ~dropback
    early = p.down.isin([1, 2])
    expl = ((dropback & (p.yards_gained >= 20)) | (rush & (p.yards_gained >= 10))).astype(int)
    rz = p.yardline_100 <= 20
    d = pd.DataFrame({
        "game_id": p.game_id, "team": p[side],
        "plays": 1, "epa": p.epa, "succ": p.success,
        "db": dropback.astype(int), "db_epa": p.epa.where(dropback, 0.0), "db_succ": p.success.where(dropback, 0.0),
        "ru": rush.astype(int), "ru_epa": p.epa.where(rush, 0.0), "ru_succ": p.success.where(rush, 0.0),
        "early": early.astype(int), "early_epa": p.epa.where(early, 0.0),
        "expl": expl, "sacks": p.sack.fillna(0), "ints": p.interception.fillna(0), "fum": p.fumble_lost.fillna(0),
        "td3c": p.third_down_converted.fillna(0), "td3f": p.third_down_failed.fillna(0),
        "rz_plays": rz.astype(int), "rz_td": (rz & (p.touchdown == 1) & (p.td_team == p.posteam)).astype(int),
    })
    return d.groupby(["game_id", "team"], as_index=False).sum(numeric_only=True)


_POS = None


def _qb_positions() -> pd.Series:
    """gsis_id -> listed position (players crosswalk), loaded once."""
    global _POS
    if _POS is None:
        _POS = pd.read_parquet(latest_path("nflverse_players", "players.parquet"), columns=["gsis_id", "position"]) \
                 .dropna(subset=["gsis_id"]).drop_duplicates("gsis_id").set_index("gsis_id").position
    return _POS


def clean_pbp(seasons: list[int]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    tg, qg, starters = [], [], []
    for s in seasons:
        path = latest_path("nflverse_pbp", f"play_by_play_{s}.parquet")
        if path is None:
            log.warning("no PBP for %s", s)
            continue
        p = pq.read_table(path, columns=PBP_COLS).to_pandas()
        p = p[p.two_point_attempt.fillna(0) == 0]
        scrim = p[((p["pass"] == 1) | (p.rush == 1)) & p.epa.notna() & p.posteam.notna()]
        off = _agg_side(scrim, "posteam").add_prefix("off_").rename(columns={"off_game_id": "game_id", "off_team": "team"})
        de = _agg_side(scrim, "defteam").add_prefix("def_").rename(columns={"def_game_id": "game_id", "def_team": "team"})
        # special teams EPA from each team's perspective
        st = p[(p.special_teams_play == 1) & p.epa.notna() & p.posteam.notna()]
        st_for = st.groupby(["game_id", "posteam"]).epa.sum().rename_axis(["game_id", "team"])
        st_against = st.groupby(["game_id", "defteam"]).epa.sum().rename_axis(["game_id", "team"])
        stt = st_for.sub(st_against, fill_value=0).rename("st_epa").reset_index()
        pen = p[(p.penalty == 1) & p.penalty_team.notna()].groupby(["game_id", "penalty_team"]).penalty_yards.sum()
        pen = pen.rename_axis(["game_id", "team"]).rename("pen_yds").reset_index()
        t = off.merge(de, on=["game_id", "team"], how="outer").merge(stt, on=["game_id", "team"], how="left") \
               .merge(pen, on=["game_id", "team"], how="left")
        t["season"] = s
        tg.append(t)
        qb = scrim[(scrim.qb_dropback == 1) & scrim.id.notna()]
        q = qb.groupby(["game_id", "posteam", "id"]).agg(db=("epa", "size"), qb_epa=("qb_epa", "sum")).reset_index()
        q = q.rename(columns={"posteam": "team", "id": "qb_id"})
        q["season"] = s
        qg.append(q)
        # actual starter = player on the team's first dropback (known at kickoff: he takes the first snaps),
        # skipping trick plays: a non-QB with fewer than 3 dropbacks in the game (e.g. a RB pass on the
        # opening play) is not the starter. Non-QBs who really played QB (Taysom Hill) have many dropbacks.
        trick = (~q.qb_id.map(_qb_positions()).eq("QB")) & (q.db < 3)
        skip = set(zip(q.game_id[trick], q.team[trick], q.qb_id[trick]))
        cand = qb[[k not in skip for k in zip(qb.game_id, qb.posteam, qb.id)]] if skip else qb
        st0 = cand.sort_values(["game_id", "play_id"]).groupby(["game_id", "posteam"]).id.first().reset_index()
        starters.append(st0.rename(columns={"posteam": "team", "id": "starter_id"}))
        log.info("pbp %s: %d plays, %d team-games", s, len(scrim), len(t))
    tg_df = pd.concat(tg, ignore_index=True).fillna({"st_epa": 0.0, "pen_yds": 0.0})
    tg_df["team"] = tg_df.team.map(franchise)
    qg_df = pd.concat(qg, ignore_index=True)
    qg_df["team"] = qg_df.team.map(franchise)
    if tg_df.duplicated(["game_id", "team"]).any():
        raise SchemaError("duplicate team-game rows")
    st_df = pd.concat(starters, ignore_index=True)
    st_df["team"] = st_df.team.map(franchise)
    return tg_df, qg_df, st_df


def apply_actual_starters(games: pd.DataFrame, starters: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Replace the schedule's listed QB with the PBP starter for completed games.

    Audit finding: the schedule feed's QB field is a *projected* starter that is sometimes never
    corrected (e.g. 37 team-games in 2024: Mariota listed for WAS while Daniels started). The
    listed value is kept in *_qb_id_listed for upcoming games and for audit.
    """
    names = pd.read_parquet(latest_path("nflverse_players", "players.parquet"), columns=["gsis_id", "display_name"]) \
              .dropna().drop_duplicates("gsis_id").set_index("gsis_id").display_name
    g = games.copy()
    stats = {}
    for side in ("home", "away"):
        g[f"{side}_qb_id_listed"] = g[f"{side}_qb_id"]
        g[f"{side}_qb_name_listed"] = g[f"{side}_qb_name"]
        m = g[["game_id", f"{side}_fr"]].merge(starters, left_on=["game_id", f"{side}_fr"], right_on=["game_id", "team"], how="left")
        actual = m.starter_id.values
        use = g.completed.values & pd.notna(actual)
        changed = use & (actual != g[f"{side}_qb_id"].values)
        stats[side] = int(changed.sum())
        g.loc[use, f"{side}_qb_id"] = actual[use]
        g.loc[changed, f"{side}_qb_name"] = [names.get(x, x) for x in actual[changed]]
    g["qb_source"] = np.where(g.completed, "pbp_first_dropback", "schedule_listed")
    return g, {"listed_qb_corrected": stats["home"] + stats["away"]}


def clean_injuries(seasons: list[int]) -> pd.DataFrame:
    """Weekly injury report joined to each player's pre-game snap share.

    Snap share = mean offense/defense snap pct over the player's last 4 appearances strictly before
    that week, looking back into the previous season (audit fix: the first version only looked
    within the season, so every week-1 absence counted as 0). Snap counts exist from 2013 —
    the 2012 file is empty, so 2012 injury features are missing, not zero.
    """
    players = pd.read_parquet(latest_path("nflverse_players", "players.parquet"), columns=["gsis_id", "pfr_id"])
    xwalk = players.dropna().drop_duplicates("pfr_id").set_index("pfr_id").gsis_id
    snaps = []
    for s in range(min(seasons) - 1, max(seasons) + 1):
        sp = latest_path("nflverse_snap_counts", f"snap_counts_{s}.parquet")
        if sp is not None:
            sc = pd.read_parquet(sp, columns=["season", "week", "pfr_player_id", "offense_pct", "defense_pct"])
            if len(sc):
                snaps.append(sc)
    sc = pd.concat(snaps, ignore_index=True)
    sc["gsis_id"] = sc.pfr_player_id.map(xwalk)
    sc = sc.dropna(subset=["gsis_id"])
    sc["key"] = sc.season * 100 + sc.week
    sc = sc.sort_values("key")
    first_snap_season = int(sc.season.min())
    out = []
    for s in seasons:
        ip = latest_path("nflverse_injuries", f"injuries_{s}.csv")
        if ip is None or s < first_snap_season:
            continue
        inj = pd.read_csv(ip, usecols=["season", "game_type", "team", "week", "gsis_id", "position", "full_name",
                                       "report_status", "practice_status", "report_primary_injury"])
        rows = []
        for w in sorted(inj.week.unique()):
            k = s * 100 + w
            prev = sc[(sc.key < k) & (sc.key >= (s - 1) * 100)]
            last = prev.groupby("gsis_id").tail(4).groupby("gsis_id").agg(
                offense_pct=("offense_pct", "mean"), defense_pct=("defense_pct", "mean"), snap_obs=("key", "size"))
            last["week"] = w
            rows.append(last.reset_index())
        share = pd.concat(rows)
        inj["team"] = inj.team.map(franchise)
        inj = inj.merge(share, on=["gsis_id", "week"], how="left")
        out.append(inj)
    df = pd.concat(out, ignore_index=True)
    df["snap_obs"] = df.snap_obs.fillna(0).astype(int)   # 0 = no appearance in the lookback window
    df[["offense_pct", "defense_pct"]] = df[["offense_pct", "defense_pct"]].fillna(0.0)
    return df


def run() -> dict:
    cfg = load_config()["settings"]
    CLEAN.mkdir(parents=True, exist_ok=True)
    games = clean_games()
    games.to_parquet(CLEAN / "games.parquet", index=False)
    seasons = list(range(cfg["first_pbp_season"], cfg["current_season"] + 1))
    tg, qg, starters = clean_pbp(seasons)
    games, qb_fix = apply_actual_starters(games, starters)
    games.to_parquet(CLEAN / "games.parquet", index=False)
    tg.to_parquet(CLEAN / "team_game.parquet", index=False)
    qg.to_parquet(CLEAN / "qb_game.parquet", index=False)
    inj = clean_injuries(list(range(2012, cfg["current_season"] + 1)))
    inj.to_parquet(CLEAN / "injuries.parquet", index=False)
    # cross-source validation: every completed game since first PBP season should have 2 team-game rows
    done = games[games.completed & (games.season >= cfg["first_pbp_season"])]
    have = tg.groupby("game_id").size()
    missing_pbp = sorted(set(done.game_id) - set(have[have == 2].index))
    report = {"games": len(games), "completed_games": int(games.completed.sum()),
              "seasons": [int(games.season.min()), int(games.season.max())], "team_game_rows": len(tg),
              "qb_game_rows": len(qg), "injury_rows": len(inj), "completed_games_missing_pbp": missing_pbp[:20],
              "n_missing_pbp": len(missing_pbp), **qb_fix}
    (CLEAN / "clean_report.json").write_text(json.dumps(report, indent=1))
    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    print(json.dumps(run(), indent=1))

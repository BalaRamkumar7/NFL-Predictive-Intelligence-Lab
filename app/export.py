"""Assemble every dashboard dataset (all computed by the pipeline — nothing illustrative) into
app/dist/dashboard_data.json, then inline it into app/dist/index.html from app/template.html."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from pipelines.ingest import ROOT, latest_path
from pipelines.teams import TEAMS

R = ROOT / "reports"
F = ROOT / "data" / "features"
C = ROOT / "data" / "clean"
DIST = ROOT / "app" / "dist"


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if (math.isnan(o) or math.isinf(o)) else round(float(o), 5)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (pd.Timestamp,)):
        return o.isoformat()
    return o


def r(x, n=4):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), n)


def build() -> dict:
    bt_rep = json.loads((R / "backtest_latest.json").read_text())
    trends = json.loads((R / "trends.json").read_text())
    dq = json.loads((R / "data_quality.json").read_text())
    arch = pd.read_parquet(ROOT / "data" / "archive" / "predictions.parquet")
    latest_version = arch.sort_values("prediction_ts").model_version.iloc[-1]      # the model behind current predictions
    model_meta = json.loads((ROOT / "models" / "registry" / latest_version / "meta.json").read_text())
    feats = pd.read_parquet(F / "game_features.parquet")
    tw = pd.read_parquet(F / "team_week.parquet")
    bt = pd.read_parquet(ROOT / "data" / "archive" / "backtest" / "latest.parquet")
    games = pd.read_parquet(C / "games.parquet")

    latest = arch.sort_values("prediction_ts").groupby("game_id").tail(1)
    done_ids = set(games[games.completed].game_id)
    latest = latest[~latest.game_id.isin(done_ids)]            # finished games move to the Final list
    cur_season = int(latest.season.max())
    official_week = int(latest[latest.status == "official"].week.min())

    preds = []
    for _, p in latest.sort_values("kickoff_utc").iterrows():
        f = feats[feats.game_id == p.game_id].iloc[0]
        preds.append({**{k: p[k] for k in ["game_id", "season", "week", "kickoff_utc", "home_team", "away_team", "status",
                                           "model_version", "prediction_ts", "p_home", "p_away", "predicted_winner", "p_lo",
                                           "p_hi", "model_spread", "confidence", "p_lr", "p_elo", "p_gbm", "p_ensemble",
                                           "p_market", "feature_snapshot_id", "baseline_p", "revision"]},
                      "inputs": json.loads(p.inputs_json), "flags": json.loads(p.flags_json),
                      "factors": json.loads(p.factors_json), "scenarios": json.loads(p.scenarios_json),
                      "venue": {"stadium": f.stadium, "roof": f.roof, "neutral": int(f.neutral), "div_game": int(f.div_game),
                                "home_rest": int(f.home_rest), "away_rest": int(f.away_rest), "travel_miles": r(f.travel_miles, 0),
                                "tz_shift": r(f.tz_shift, 0), "spread_line": r(f.spread_line, 1), "total_line": r(f.total_line, 1)},
                      "weather": "No pregame forecast feed reachable from the build environment (Open-Meteo/NWS blocked). "
                                 "Backtest: actual game weather added no predictive value (oracle ablation)." if f.roof not in ("dome", "closed")
                                 else "Indoor venue — weather not applicable."})

    # ---- team intelligence ----
    nxt = tw[(~tw.completed) & (tw.season == cur_season)].sort_values("kickoff_utc").groupby("team").head(1)
    elo_now = {}
    for _, g in feats[(~feats.completed) & (feats.season == cur_season)].sort_values("kickoff_utc").iterrows():
        elo_now.setdefault(g.home_fr, g.elo_home)
        elo_now.setdefault(g.away_fr, g.elo_away)
    qb_now = {}
    for _, g in feats[(feats.season == cur_season)].sort_values("kickoff_utc").iterrows():
        for side in ("home", "away"):
            if isinstance(g[f"{side}_qb_name"], str):     # future weeks have no listed starter yet
                qb_now[g[f"{side}_fr"]] = (g[f"{side}_qb_name"], g[f"{side}_qb_rating"])
    rem = feats[(~feats.completed) & (feats.season == cur_season)]
    teams = []
    for _, t in nxt.iterrows():
        code = t.team
        played = tw[(tw.team == code) & (tw.season == cur_season) & tw.completed].sort_values("kickoff_utc")
        series = []
        for _, g in tw[(tw.team == code) & (tw.season == cur_season)].sort_values("kickoff_utc").iterrows():
            fe = feats[feats.game_id == g.game_id].iloc[0]
            e = fe.elo_home if fe.home_fr == code else fe.elo_away
            series.append({"week": int(g.week), "opp": g.opp, "home": int(g.is_home), "completed": bool(g.completed),
                           "pf": r(g.pts_for, 0), "pa": r(g.pts_against, 0),
                           "g_net_epa": r((g.g_off_epa_sum / g.off_plays) - (g.g_def_epa_sum / g.def_plays)) if g.completed and g.off_plays else None,
                           "pre_off_epa": r(g.r_off_epa), "pre_def_epa": r(g.r_def_epa), "pre_elo": r(e, 1)})
        my_rem = rem[(rem.home_fr == code) | (rem.away_fr == code)]
        opp_elo = [(g.elo_away if g.home_fr == code else g.elo_home) for _, g in my_rem.iterrows()]
        hist = []
        for s, d in tw[(tw.team == code) & tw.completed].groupby("season"):
            dd = d.sort_values("kickoff_utc")
            hist.append({"season": int(s), "wins": float(dd.g_win.sum()), "games": len(dd),
                         "net_epa": r((dd.g_off_epa_sum.sum() / dd.off_plays.sum()) - (dd.g_def_epa_sum.sum() / dd.def_plays.sum())),
                         "pt_diff": r((dd.pts_for - dd.pts_against).sum(), 0)})
        qn, qr = qb_now.get(code, (None, None))
        teams.append({"team": code, "name": TEAMS[code][3], "color": TEAMS[code][4], "elo": r(elo_now.get(code), 1),
                      "wins": int((played.g_win == 1).sum()), "losses": int((played.g_win == 0).sum()),
                      "ties": int((played.g_win == 0.5).sum()), "games": len(played),
                      "off_epa": r(t.r_off_epa), "def_epa": r(t.r_def_epa), "net_epa": r(t.r_off_epa - t.r_def_epa),
                      "off_pass": r(t.r_off_pass_epa), "off_rush": r(t.r_off_rush_epa), "def_pass": r(t.r_def_pass_epa),
                      "def_rush": r(t.r_def_rush_epa), "off_sr": r(t.r_off_sr), "def_sr": r(t.r_def_sr),
                      "off_expl": r(t.r_off_expl), "def_expl": r(t.r_def_expl), "off_sack": r(t.r_off_sack_rate),
                      "def_sack": r(t.r_def_sack_rate), "off_to": r(t.r_off_to_rate), "def_to": r(t.r_def_to_rate),
                      "off_3d": r(t.r_off_3d), "def_3d": r(t.r_def_3d), "off_rz": r(t.r_off_rz_td), "st_epa": r(t.r_st_epa),
                      "pt_diff": r(t.r_pt_diff, 2), "form_net": r(t.r_off_epa_form - t.r_def_epa_form),
                      "season_pd": r(t.r_season_pd, 0), "qb": qn, "qb_rating": r(qr),
                      "remaining_opp_elo": r(np.mean(opp_elo), 1) if opp_elo else None, "remaining_games": len(opp_elo),
                      "series": series, "history": hist})
    teams.sort(key=lambda x: -(x["elo"] or 0))

    # ---- matchup detail: recent games + head-to-head ----
    matchups = {}
    for p in preds:
        h, a = p["home_team"], p["away_team"]
        g = games[(games.completed) & (((games.home_fr == h) & (games.away_fr == a)) | ((games.home_fr == a) & (games.away_fr == h)))]
        h2h = [{"season": int(x.season), "week": int(x.week), "home": x.home_team, "away": x.away_team, "hs": int(x.home_score),
                "as": int(x.away_score), "home_qb": x.home_qb_name, "away_qb": x.away_qb_name, "home_coach": x.home_coach,
                "away_coach": x.away_coach} for x in g.sort_values("kickoff_utc").tail(6).itertuples()]
        matchups[p["game_id"]] = {"h2h": h2h[::-1]}

    # ---- players & injuries ----
    inj = pd.read_parquet(C / "injuries.parquet")
    inj = inj[inj.season == cur_season]
    wk_avail = sorted(inj.week.unique())
    inj_rows = []
    for w in wk_avail[-2:]:
        d = inj[(inj.week == w) & inj.report_status.notna()].copy()
        d["snap"] = d[["offense_pct", "defense_pct"]].max(axis=1)
        for x in d.sort_values("snap", ascending=False).itertuples():
            inj_rows.append({"week": int(w), "team": x.team, "player": x.full_name, "pos": x.position, "status": x.report_status,
                             "practice": x.practice_status if isinstance(x.practice_status, str) else None,
                             "injury": x.report_primary_injury if isinstance(x.report_primary_injury, str) else None,
                             "snap_off": r(x.offense_pct, 3), "snap_def": r(x.defense_pct, 3)})
    qbs = []
    for p in preds:
        if p["status"] != "official":
            continue
        for side in ("home", "away"):
            sc = next((s for s in p["scenarios"] if s["id"] == f"{side}_qb_out"), None)
            base = p["p_home"] if side == "home" else p["p_away"]
            alt = (sc["p_home"] if side == "home" else 1 - sc["p_home"]) if sc else None
            qbs.append({"team": p[f"{side}_team"], "opp": p["away_team" if side == "home" else "home_team"],
                        "qb": p["inputs"][f"{side}_qb"], "rating": p["inputs"][f"{side}_qb_rating"],
                        "backup": sc["label"].split("→ ")[1].replace(" starts", "") if sc else None,
                        "win_prob": base, "win_prob_without": alt, "delta_pp": (alt - base) * 100 if alt is not None else None})
    snaps = None
    sp = latest_path("nflverse_snap_counts", f"snap_counts_{cur_season}.parquet")
    if sp:
        s = pd.read_parquet(sp)
        s = s[s.week >= s.week.max() - 3]
        agg = s.groupby(["team", "player", "position"]).agg(games=("week", "nunique"), off=("offense_pct", "mean"),
                                                            de=("defense_pct", "mean"), st=("st_pct", "mean")).reset_index()
        agg["team"] = agg.team.replace({"OAK": "LV"})
        snaps = [{"team": x.team, "player": x.player, "pos": x.position, "games": int(x.games), "off": r(x.off, 3),
                  "def": r(x.de, 3), "st": r(x.st, 3)} for x in agg[(agg.off >= .5) | (agg.de >= .5)].itertuples()]

    # ---- model lab: game-level backtest for disagreement explorer ----
    btg = bt[bt.season >= 2010].merge(games[["game_id", "home_team", "away_team", "home_score", "away_score", "game_type", "kickoff_utc"]], on="game_id")
    bt_games = [{"g": x.game_id, "s": int(x.season), "w": int(x.week), "h": x.home_team, "a": x.away_team,
                 "hs": int(x.home_score), "as": int(x.away_score), "y": int(x.y), "gt": x.game_type, "k": x.kickoff_utc.isoformat(),
                 **{m: r(getattr(x, m), 3) for m in ["elo", "lr", "gbm", "ensemble", "market", "record_pd", "lr_inj"]}}
                for x in btg.itertuples()]
    # ---- archive: live predictions (all revisions) + this season's walk-forward history ----
    res = games.set_index("game_id")
    from backend.reproduce import reproduce
    rep_status = reproduce().set_index(["game_id", "revision"]).status
    live = []
    for _, p in arch.sort_values(["game_id", "revision"]).iterrows():
        g = res.loc[p.game_id]
        live.append({k: p[k] for k in ["game_id", "week", "home_team", "away_team", "prediction_ts", "model_version", "p_home",
                                       "predicted_winner", "feature_snapshot_id", "revision", "status", "confidence"]}
                    | {"reproducible": rep_status.get((p.game_id, p.revision), "unknown"),
                       "result": None if not g.completed else f"{g.away_team} {int(g.away_score)}–{int(g.home_score)} {g.home_team}",
                       "inputs": json.loads(p.inputs_json)})
    season_bt = [x for x in bt_games if x["s"] == cur_season]
    # ---- live scorecard: the last prediction archived BEFORE kickoff for every finished game ----
    finals = []
    for gid, rows in arch.groupby("game_id"):
        g = res.loc[gid]
        if not g.completed:
            continue
        pre = rows[pd.to_datetime(rows.prediction_ts, utc=True) < g.kickoff_utc].sort_values("revision")
        if pre.empty:
            continue
        p = pre.iloc[-1]
        y = 1.0 if g.result > 0 else 0.0 if g.result < 0 else 0.5
        pick_home = p.p_home >= .5
        finals.append({"game_id": gid, "week": int(p.week), "kickoff_utc": g.kickoff_utc.isoformat(),
                       "home_team": g.home_team, "away_team": g.away_team, "home_score": int(g.home_score), "away_score": int(g.away_score),
                       "p_home": float(p.p_home), "p_market": None if pd.isna(p.p_market) else float(p.p_market),
                       "pick": p.home_team if pick_home else p.away_team, "confidence": p.confidence, "revision": int(p.revision),
                       "prediction_ts": p.prediction_ts, "tie": y == 0.5, "correct": None if y == 0.5 else bool(pick_home == (y == 1)),
                       "market_correct": None if y == 0.5 or pd.isna(p.p_market) else bool((p.p_market >= .5) == (y == 1)),
                       "log_loss": None if y == 0.5 else float(-np.log(p.p_home if y == 1 else 1 - p.p_home)),
                       "market_log_loss": None if y == 0.5 or pd.isna(p.p_market) else float(-np.log(p.p_market if y == 1 else 1 - p.p_market))})
    finals.sort(key=lambda x: x["kickoff_utc"], reverse=True)
    feature_dict = json.loads((F / "feature_dictionary.json").read_text())

    data = {"meta": {"season": cur_season, "official_week": official_week, "generated_at": dq["generated_at"],
                     "model": model_meta, "backtest_run": bt_rep["run_id"], "selection": bt_rep["selection"],
                     "backtest_window": bt_rep["window"], "n_backtest": bt_rep["n_common"],
                     "confidence_tiers": bt_rep["confidence_tiers"],
                     "audit": json.loads((R / "audit" / "summary.json").read_text()) if (R / "audit" / "summary.json").exists() else None},
            "predictions": preds, "teams": teams, "matchups": matchups,
            "players": {"injuries": inj_rows, "injury_weeks": [int(w) for w in wk_avail[-2:]], "qbs": qbs, "snaps": snaps},
            "trends": trends, "model": {k: bt_rep[k] for k in ["leaderboard", "per_season", "calibration", "bands", "comparisons",
                                                                 "ablations", "splits", "by_team"]}
                      | {"stack_weights": bt_rep["meta"]["stack_weights"], "blend_weights": bt_rep["meta"]["blend_weights"],
                         "lr_C": bt_rep["meta"]["lr_C"], "gbm_params": bt_rep["meta"]["gbm_params"], "games": bt_games},
            "health": dq, "archive": {"live": live, "season_backtest": season_bt, "finals": finals}, "feature_dictionary": feature_dict}
    return clean(data)


def main():
    DIST.mkdir(parents=True, exist_ok=True)
    data = build()
    txt = json.dumps(data, separators=(",", ":"), default=str)
    (DIST / "dashboard_data.json").write_text(txt)
    tpl = (ROOT / "app" / "template.html").read_text()
    html = tpl.replace("/*__DATA__*/null", txt.replace("</", "<\\/"))
    (DIST / "index.html").write_text(html)
    print(f"dashboard data {len(txt)/1e6:.2f} MB -> {DIST/'index.html'}")


if __name__ == "__main__":
    main()

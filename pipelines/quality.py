"""Data-quality and source-health report -> reports/data_quality.json."""
from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from pipelines.ingest import MANIFEST, ROOT, latest_path, load_config, _read_latest

CLEAN = ROOT / "data" / "clean"
FEAT = ROOT / "data" / "features"


def cross_validate_team_stats() -> dict:
    """Compare our PBP aggregates with nflverse's independently published team box stats."""
    p = latest_path("nflverse_team_stats", "stats_team_week_2026.csv")
    if p is None:
        return {"status": "unavailable"}
    st = pd.read_csv(p)
    st["team"] = st.team.replace({"OAK": "LV", "SD": "LAC", "STL": "LA"})
    tg = pd.read_parquet(CLEAN / "team_game.parquet")
    m = st.merge(tg, on=["game_id", "team"])
    return {"rows_compared": len(m),
            "sacks_exact_match": float((m.sacks_suffered == m.off_sacks).mean()),
            "interceptions_exact_match": float((m.passing_interceptions == m.off_ints).mean()),
            "epa_correlation": float(np.corrcoef(m.passing_epa + m.rushing_epa, m.off_epa)[0, 1]),
            "note": "EPA differs slightly by design (box EPA attributes scrambles/penalty plays differently)."}


def content_freshness(now, games: pd.DataFrame, latest: dict) -> list[dict]:
    """Freshness judged from the data itself, not from when we downloaded it (audit fix).

    A download can be minutes old while its contents are days stale, so each check looks at what the
    feed contains relative to the schedule."""
    out = []
    lag = games[(~games.completed) & (games.kickoff_utc < now - pd.Timedelta(hours=8))]
    last_done = games[games.completed].kickoff_utc.max()
    out.append({"feed": "results", "ok": len(lag) == 0,
                "detail": f"latest final kicked off {last_done:%Y-%m-%d %H:%M} UTC; {len(lag)} games >8h past kickoff without a result"})
    up = games[(~games.completed) & (games.kickoff_utc > now)]
    if len(up):
        s, w = int(up.iloc[0].season), int(up.iloc[0].week)
        playing = set(up[(up.season == s) & (up.week == w)][["home_fr", "away_fr"]].values.ravel())
        ip = latest_path("nflverse_injuries", f"injuries_{s}.csv")
        rep_teams = set()
        if ip is not None:
            raw = pd.read_csv(ip, usecols=["team", "week"])
            rep_teams = set(raw[raw.week == w].team.replace({"OAK": "LV", "SD": "LAC", "STL": "LA"}))
        days_to_kick = (up.iloc[0].kickoff_utc - now).total_seconds() / 86400
        out.append({"feed": f"injury report week {w}", "ok": len(playing & rep_teams) == len(playing) or days_to_kick > 2,
                    "detail": f"{len(playing & rep_teams)}/{len(playing)} teams playing week {w} have a report; "
                              f"first kickoff in {days_to_kick:.1f} days (reports are due Wed–Fri)"})
        missing_lines = up[(up.season == s) & (up.week == w) & up.p_home_mkt.isna()]
        out.append({"feed": f"market lines week {w}", "ok": missing_lines.empty,
                    "detail": f"{len(missing_lines)} week-{w} games without a moneyline (snapshot time unknown)"})
    dp = latest_path("nflverse_depth_charts", f"depth_charts_{int(games.season.max())}.parquet")
    if dp is not None:
        dt = pd.to_datetime(pd.read_parquet(dp, columns=["dt"]).dt.max(), utc=True)
        age = (now - dt).total_seconds() / 3600
        out.append({"feed": "depth charts", "ok": age < 48, "detail": f"latest snapshot {dt:%Y-%m-%d %H:%M} UTC ({age:.0f} h old)"})
    return out


def run() -> dict:
    now = datetime.now(timezone.utc)
    cfg = load_config()
    latest = _read_latest()
    man = pd.read_json(MANIFEST, lines=True) if MANIFEST.exists() else pd.DataFrame()
    games = pd.read_parquet(CLEAN / "games.parquet")
    tg = pd.read_parquet(CLEAN / "team_game.parquet")
    qg = pd.read_parquet(CLEAN / "qb_game.parquet")
    inj = pd.read_parquet(CLEAN / "injuries.parquet")
    feats = pd.read_parquet(FEAT / "game_features.parquet")
    clean_rep = json.loads((CLEAN / "clean_report.json").read_text())

    sources = []
    for name, src in cfg["sources"].items():
        recs = [v for k, v in latest.items() if k.startswith(name + "/")]
        last = max((r["retrieved_at"] for r in recs), default=None)
        fails = man[(man.source == name) & (man.status == "failed")] if len(man) else []
        age_h = (now - datetime.fromisoformat(last)).total_seconds() / 3600 if last else None
        sources.append({
            "source": name, "enabled": src.get("enabled", False), "url": src.get("url", ""),
            "categories": src.get("categories", []), "seasons": src.get("seasons", ""),
            "update_frequency": src.get("update_frequency", ""), "license": src.get("license", ""),
            "files": len(recs), "bytes": int(sum(r["bytes"] for r in recs)), "last_success": last,
            "age_hours": round(age_h, 1) if age_h is not None else None,
            "stale": bool(age_h is not None and age_h > 2 * src.get("refresh_hours", 24) and src.get("enabled")),
            "failed_attempts": int(len(fails)), "status": ("disabled — " + src.get("reason_disabled", "")) if not src.get("enabled") else
            ("ok" if recs else "never retrieved"), "cost": "free" if src.get("enabled") else "n/a",
        })

    done = feats[feats.completed & (feats.season >= 2006)]
    key_feats = ["elo_diff", "d_net_epa", "d_qb_rating", "rest_diff", "travel_miles", "p_home_mkt", "spread_line",
                 "d_inj_off", "temp", "wind"]
    missing = {c: round(float(done[c].isna().mean()), 4) for c in key_feats}
    lst = inj[inj.report_status.isin(["Out", "Doubtful"])]
    inj_cov = lst.assign(ok=lst.snap_obs > 0).groupby("season").ok.mean().to_dict() if "snap_obs" in lst else {}
    cov = []
    for s, d in games[games.season >= 2003].groupby("season"):
        sid = d.game_id
        cov.append({"season": int(s), "games": len(d), "completed": int(d.completed.sum()),
                    "pbp": float(tg[tg.game_id.isin(sid)].game_id.nunique() / max(1, d.completed.sum())),
                    "market": float(d.p_home_mkt.notna().mean()), "weather_obs": float(d.temp.notna().mean()),
                    # audit fix: report the share of Out/Doubtful rows that have snap-share history (2012 = 0, not "yes")
                    "injuries": inj_cov.get(int(s), 0.0), "starting_qb": float(d.home_qb_id.notna().mean()),
                    "qb_from_pbp": float((d.qb_source == "pbp_first_dropback").mean()) if "qb_source" in d else 0.0})
    rep = {
        "generated_at": now.isoformat(timespec="seconds"),
        "totals": {"games": len(games), "completed_games": int(games.completed.sum()),
                   "seasons": [int(games.season.min()), int(games.season.max())],
                   "pbp_seasons": [int(tg.season.min()), int(tg.season.max())],
                   "franchises": int(pd.concat([games.home_fr, games.away_fr]).nunique()),
                   "dropback_players": int(qg.qb_id.nunique()), "injury_report_players": int(inj.gsis_id.nunique()),
                   "team_game_rows": len(tg), "raw_bytes": int(sum(r["bytes"] for r in latest.values()))},
        "duplicates": {"games": int(games.game_id.duplicated().sum()),
                       "team_game": int(tg.duplicated(["game_id", "team"]).sum())},
        "schema_checks": "passed (clean step raises on missing columns, duplicate ids, inconsistent scores, out-of-range odds)",
        "completed_games_missing_pbp": clean_rep["n_missing_pbp"],
        "missing_rates_2006plus": missing, "coverage": cov, "sources": sources,
        "ingest_attempts": int(len(man)), "ingest_failures": int((man.status == "failed").sum()) if len(man) else 0,
        "cross_validation": cross_validate_team_stats(),
        "content_freshness": content_freshness(now, games, latest),
        "qb_listed_corrected": clean_rep.get("listed_qb_corrected"),
        "data_kinds": {"real_connected": [s["source"] for s in sources if s["enabled"] and s["files"]],
                       "unavailable": [s["source"] for s in sources if not s["enabled"]],
                       "sample_or_synthetic": []},
    }
    (ROOT / "reports" / "data_quality.json").write_text(json.dumps(rep, indent=1, default=float))
    return rep


if __name__ == "__main__":
    r = run()
    print(json.dumps({k: r[k] for k in ["totals", "duplicates", "missing_rates_2006plus", "cross_validation"]}, indent=1))

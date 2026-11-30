"""Tests for the critical, leakage-sensitive logic. Run: python -m pytest -q"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from analysis.trends import bh, fit_offset_logit
from evaluation import metrics as M
from features.build import decayed_state, injury_features, team_sequences
from models.elo import EloParams, expected, run_elo, update
from pipelines.clean import american_to_prob, devig
from pipelines.ingest import ROOT
from pipelines.teams import franchise, haversine_miles, tz_shift

FEAT = ROOT / "data" / "features" / "game_features.parquet"
needs_data = pytest.mark.skipif(not FEAT.exists(), reason="pipeline outputs not built")


# ---------- odds & probabilities ----------
def test_american_odds_and_devig():
    assert american_to_prob(-150) == pytest.approx(0.6)
    assert american_to_prob(150) == pytest.approx(0.4)
    ph, over = devig(american_to_prob(-110), american_to_prob(-110))
    assert ph == pytest.approx(0.5)
    assert over == pytest.approx(0.0476, abs=1e-3)
    h, _ = devig(american_to_prob(-200), american_to_prob(170))
    a, _ = devig(american_to_prob(170), american_to_prob(-200))
    assert h + a == pytest.approx(1.0)


# ---------- Elo ----------
def test_elo_expected_symmetric_and_update_zero_sum():
    assert expected(0) == 0.5
    assert expected(100) + expected(-100) == pytest.approx(1.0)
    nh, na, e = update(1500, 1500, 7, False, EloParams())
    assert nh + na == pytest.approx(3000)
    assert nh > 1500 and e > 0.5          # home field makes home the favourite
    nh2, _, _ = update(1500, 1500, 28, False, EloParams())
    assert nh2 > nh                        # margin of victory matters


def _toy_games():
    return pd.DataFrame({"game_id": ["g1", "g2", "g3"], "season": [2020, 2020, 2020],
                         "home_fr": ["A", "A", "B"], "away_fr": ["B", "C", "C"],
                         "result": [10.0, -3.0, np.nan], "neutral": [0, 0, 0]})


def test_elo_is_leak_free():
    g = _toy_games()
    base = run_elo(g)
    g2 = g.copy()
    g2.loc[1, "result"] = 40.0            # change game 2's outcome
    alt = run_elo(g2)
    # ratings entering games 1 and 2 are unaffected; only later games see the change
    pd.testing.assert_frame_equal(base.iloc[:2], alt.iloc[:2])
    assert base.iloc[2].elo_away != alt.iloc[2].elo_away


def test_elo_season_regression():
    g = pd.DataFrame({"game_id": ["a", "b"], "season": [2020, 2021], "home_fr": ["A", "A"], "away_fr": ["B", "B"],
                      "result": [30.0, np.nan], "neutral": [0, 0]})
    r = run_elo(g, EloParams(revert=1.0))
    assert r.iloc[1].elo_home == pytest.approx(EloParams().mean)


# ---------- identity ----------
def test_franchise_mapping_and_geo():
    assert franchise("OAK") == "LV" and franchise("SD") == "LAC" and franchise("STL") == "LA" and franchise("KC") == "KC"
    assert 2400 < haversine_miles("NE", "SEA") < 2600
    assert tz_shift("SEA", "NE") == 3 and tz_shift("NE", "SEA") == -3


# ---------- rolling features are pregame-only ----------
def _seq():
    games = pd.DataFrame({
        "game_id": [f"g{i}" for i in range(6)], "season": [2020] * 6, "week": range(1, 7),
        "kickoff_utc": pd.date_range("2020-09-01", periods=6, freq="7D", tz="UTC"),
        "home_fr": ["A", "B", "A", "B", "A", "B"], "away_fr": ["B", "A", "B", "A", "B", "A"],
        "home_score": [20, 17, 24, 10, 31, np.nan], "away_score": [10, 21, 3, 14, 7, np.nan],
        "completed": [True] * 5 + [False], "postseason": [0] * 6})
    cols = ["plays", "epa", "succ", "db", "db_epa", "db_succ", "ru", "ru_epa", "ru_succ", "early", "early_epa", "expl",
            "sacks", "ints", "fum", "td3c", "td3f", "rz_plays", "rz_td"]
    rows = []
    rng = np.random.default_rng(0)
    for g in games.itertuples():
        if not g.completed:
            continue
        for t in (g.home_fr, g.away_fr):
            r = {"game_id": g.game_id, "team": t, "season": 2020, "st_epa": 0.0, "pen_yds": 40.0}
            for side in ("off", "def"):
                for c in cols:
                    r[f"{side}_{c}"] = float(rng.integers(5, 60))
                r[f"{side}_epa"] = float(rng.normal(0, 5))
            rows.append(r)
    return games, pd.DataFrame(rows)


def test_decayed_state_ignores_current_and_future_games():
    games, tg = _seq()
    s1 = team_sequences(games, tg)
    f1 = decayed_state(s1, lam=0.9, season_decay=0.5, prior_games=2.0)
    tg2 = tg.copy()
    tg2.loc[tg2.game_id == "g3", "off_epa"] += 500.0        # perturb game 3 stats only
    s2 = team_sequences(games, tg2)
    f2 = decayed_state(s2, lam=0.9, season_decay=0.5, prior_games=2.0)
    idx = s1.reset_index().set_index(["game_id", "team"])["index"]
    for gid in ["g0", "g1", "g2", "g3"]:                     # up to and including g3 must be identical
        for t in ("A", "B"):
            assert f1.loc[idx[(gid, t)], "off_epa"] == pytest.approx(f2.loc[idx[(gid, t)], "off_epa"])
    assert f1.loc[idx[("g4", "A")], "off_epa"] != pytest.approx(f2.loc[idx[("g4", "A")], "off_epa"])


def test_injury_features_weighting():
    inj = pd.DataFrame({"season": [2024] * 4, "week": [3] * 4, "team": ["KC"] * 4,
                        "report_status": ["Out", "Questionable", None, "Out"], "position": ["WR", "CB", "TE", "QB"],
                        "offense_pct": [0.9, 0.0, 0.8, 1.0], "defense_pct": [0.0, 0.8, 0.0, 0.0]})
    r = injury_features(inj).iloc[0]
    assert r.off_lost == pytest.approx(0.9)        # QB excluded (handled by QB model), unlisted ignored
    assert r.def_lost == pytest.approx(0.2)        # questionable counts 0.25


# ---------- metrics ----------
def test_metrics():
    y = np.array([1, 0, 1, 0])
    s = M.summary(y, np.array([0.9, 0.1, 0.8, 0.3]))
    assert s["accuracy"] == 1.0 and s["auc"] == 1.0
    assert M.summary(y, np.full(4, 0.5))["log_loss"] == pytest.approx(math.log(2))
    rng = np.random.default_rng(1)
    p = rng.uniform(0.05, 0.95, 20000)
    yy = (rng.uniform(size=p.size) < p).astype(float)
    assert M.ece(yy, p) < 0.02                      # calibrated by construction


def test_offset_logit_recovers_coefficient_and_bh():
    rng = np.random.default_rng(2)
    n = 20000
    off = rng.normal(0, 1, n)
    x = rng.integers(0, 2, n).astype(float)
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-(off + 0.4 * x)))).astype(float)
    b, se, _ = fit_offset_logit(y, off, np.column_stack([np.ones(n), x]))
    assert b[1] == pytest.approx(0.4, abs=4 * se[1])
    q = bh([0.01, 0.04, 0.03, 0.5])
    assert all(q >= [0.01, 0.04, 0.03, 0.5]) and q.max() <= 1


# ---------- built artefacts ----------
@needs_data
def test_features_have_no_same_game_leakage():
    f = pd.read_parquet(FEAT)
    done = f[f.completed & (f.season >= 2010)]
    # correlation of the pregame point-diff feature with *this* game's margin must be modest;
    # if the game itself had leaked in it would be large
    assert abs(np.corrcoef(done.d_pt_diff, done.result)[0, 1]) < 0.45
    # upcoming games must have features without results
    up = f[~f.completed]
    assert up.result.isna().all() and up.elo_diff.notna().all()


@needs_data
def test_prediction_archive_integrity():
    a = pd.read_parquet(ROOT / "data" / "archive" / "predictions.parquet")
    assert a.prediction_id.is_unique
    assert np.allclose(a.p_home + a.p_away, 1.0)
    assert (a.p_lo <= a.p_hi).all() and a.p_lo.between(0, 1).all() and a.p_hi.between(0, 1).all()
    # (the old check here used `|` and could never fail — audit finding)
    assert a.model_version.notna().all() and a.feature_snapshot_id.notna().all()
    for _, g in a.groupby("game_id"):
        assert sorted(g.revision) == list(range(1, len(g) + 1))


@needs_data
def test_predict_rerun_does_not_overwrite():
    from backend import predict
    path = ROOT / "data" / "archive" / "predictions.parquet"
    before = pd.read_parquet(path)
    predict.run()                                    # same inputs + version -> nothing new appended
    after = pd.read_parquet(path)
    assert len(after) == len(before)
    pd.testing.assert_frame_equal(before, after.iloc[: len(before)])


@needs_data
def test_dashboard_payload():
    p = ROOT / "app" / "dist" / "dashboard_data.json"
    txt = p.read_text()
    assert "NaN" not in txt and "Infinity" not in txt
    d = json.loads(txt)
    for g in d["predictions"]:
        assert g["p_home"] + g["p_away"] == pytest.approx(1.0)
        assert g["factors"] and g["scenarios"]
    assert d["model"]["leaderboard"] and d["trends"]["tests"] and d["teams"]
    assert len(d["teams"]) == 32


@needs_data
def test_api_responses_validate():
    from fastapi.testclient import TestClient
    from backend.api import app
    c = TestClient(app)
    r = c.get("/predictions", params={"week": 7})
    assert r.status_code == 200 and len(r.json()) > 0
    g = r.json()[0]
    assert abs(g["p_home"] + g["p_away"] - 1) < 1e-9
    assert c.get(f"/predictions/{g['game_id']}/history").status_code == 200
    assert c.get("/predictions/nope/history").status_code == 404
    assert c.get("/models/leaderboard").json()["selection"]["production_model"]

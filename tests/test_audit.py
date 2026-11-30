"""Regression tests for the defects found in the 2026-10-21 audit (docs/audit-2026-10-21.md).

Most of these would have failed on the pre-audit code. The truncation-invariance and walk-forward
tests guard properties the audit confirmed already held, so they cannot silently regress.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from pipelines.ingest import ROOT

CLEAN = ROOT / "data" / "clean"
FEAT = ROOT / "data" / "features" / "game_features.parquet"
needs_data = pytest.mark.skipif(not FEAT.exists(), reason="pipeline outputs not built")


def _clean():
    return tuple(pd.read_parquet(CLEAN / f) for f in ["games.parquet", "team_game.parquet", "qb_game.parquet", "injuries.parquet"])


# ---------- temporal leakage: end-to-end truncation invariance on the real data ----------
@needs_data
@pytest.mark.parametrize("cutoff", ["2016-11-15", "2026-10-01"])
def test_features_invariant_to_deleting_the_future(cutoff):
    """Delete every result, stat and injury report from `cutoff` on; every feature of every game
    that kicked off before `cutoff` must be bit-for-bit unchanged."""
    from features.build import OUTCOME_COLS, compute
    games, tg, qg, inj = _clean()
    full, _ = compute(games, tg, qg, inj)
    cut = pd.Timestamp(cutoff, tz="UTC")
    g = games.copy()
    fut = g.kickoff_utc >= cut
    g.loc[fut, ["home_score", "away_score", "result", "total", "home_win", "temp", "wind"]] = np.nan
    g.loc[fut, "completed"] = False
    later = set(g[fut].game_id)
    wk = g.groupby(["season", "week"]).kickoff_utc.min().reset_index()
    i = inj.merge(wk[wk.kickoff_utc < cut][["season", "week"]], on=["season", "week"])
    trunc, _ = compute(g, tg[~tg.game_id.isin(later)], qg[~qg.game_id.isin(later)], i)
    a = full[full.kickoff_utc < cut].set_index("game_id")
    b = trunc.set_index("game_id").loc[a.index]
    cols = [c for c in a.select_dtypes("number").columns if c not in OUTCOME_COLS]
    diff = (a[cols] - b[cols]).abs().max()
    assert (diff.fillna(0) < 1e-9).all(), diff[diff > 1e-9].to_dict()
    assert (a.feature_snapshot_id == b.feature_snapshot_id).all()


# ---------- the backtest loop itself is chronological ----------
@needs_data
def test_walk_forward_never_trains_on_test_or_later(monkeypatch):
    from evaluation import backtest as B
    from models import zoo
    calls = []

    class SpyBase:
        family, label = "spy", "spy"

        def __init__(self, name="spy", *a, **k):
            self.name, self.C, self.params, self.groups, self.features = name, 0.1, {}, [], []

        def fit(self, tr, va=None):
            self.tr_max = int(tr.season.max())
            self.va = None if va is None or not len(va) else (int(va.season.min()), int(va.season.max()))
            return self

        def predict(self, te):
            calls.append((self.name, self.tr_max, self.va, int(te.season.min()), int(te.season.max())))
            return np.full(len(te), 0.55)

    names = ["home_rate", "record_pd", "elo_lr", "elo", "lr", "gbm", "market", "lr_inj"]
    monkeypatch.setattr(B, "base_models", lambda include_injuries=False: [SpyBase(n) for n in names[: 8 if include_injuries else 7]])
    monkeypatch.setattr(B, "LR", lambda groups, name, label, grid=(): SpyBase(name))
    picks_seen = []
    real_choose = B.choose
    monkeypatch.setattr(B, "choose", lambda past: (picks_seen.append(int(past.season.max())) or real_choose(past)))
    df = B.load()
    df = df[df.season <= 2016]
    bt, meta = B.walk_forward(df)
    assert calls
    for name, tr_max, va, te_min, te_max in calls:
        assert te_min == te_max                       # one season at a time
        assert tr_max <= te_min - 2, (name, tr_max, te_min)
        assert va is None or va == (te_min - 1, te_min - 1), (name, va, te_min)
    # as-deployed selection only ever sees seasons before the one it picks for
    for S, past_max in zip(sorted(meta["as_deployed_picks"]), picks_seen):
        assert past_max < S


# ---------- identifiers / source corrections ----------
@needs_data
def test_starting_qb_is_first_snap_qb_for_completed_games():
    g = pd.read_parquet(CLEAN / "games.parquet")
    row = g[g.game_id == "2024_10_PIT_WAS"].iloc[0]
    assert row.home_qb_name == "Jayden Daniels" and row.home_qb_name_listed == "Marcus Mariota"
    done = g[g.completed & (g.season >= 2003)]
    assert (done.qb_source == "pbp_first_dropback").mean() > 0.99
    assert (g[~g.completed].qb_source == "schedule_listed").all()


@needs_data
def test_trick_play_passer_is_not_the_starter():
    # 2026 wk 9: Derrick Henry (RB) threw on BAL's first dropback; Joe Fagnano started at QB
    g = pd.read_parquet(CLEAN / "games.parquet").set_index("game_id")
    assert g.loc["2026_09_JAX_BAL", "home_qb_name"] == "Joe Fagnano"
    assert g.loc["2019_05_CLE_SF", "away_qb_name"] == "Baker Mayfield"   # OBJ trick pass
    # non-QBs who genuinely started at QB are kept
    assert g.loc["2020_12_NO_DEN", "home_qb_name"] == "Kendall Hinton"
    assert g.loc["2020_11_ATL_NO", "home_qb_name"] == "Taysom Hill"


@needs_data
def test_injury_features_missing_when_snap_data_missing():
    f = pd.read_parquet(FEAT)
    assert f[f.season == 2012].d_inj_off.isna().all()          # was silently 0.0 before the audit
    inj = pd.read_parquet(CLEAN / "injuries.parquet")
    out = inj[inj.report_status.isin(["Out", "Doubtful"])]
    wk1 = out[out.week == 1]
    assert (wk1.snap_obs > 0).mean() > 0.5                       # was 0% before the audit


def test_tz_shift_respects_arizona_dst():
    from pipelines.teams import tz_shift
    sept = datetime(2024, 9, 15, 20, tzinfo=timezone.utc)
    dec = datetime(2024, 12, 15, 20, tzinfo=timezone.utc)
    assert tz_shift("LA", "ARI", sept) == 0 and tz_shift("LA", "ARI", dec) == 1
    assert tz_shift("SEA", "NE", sept) == 3


# ---------- model selection rule ----------
def test_selection_rule_tests_every_simpler_candidate():
    from evaluation import backtest as B
    rng = np.random.default_rng(0)
    n = 4000
    truth = rng.uniform(0.3, 0.75, n)
    y = (rng.uniform(size=n) < truth).astype(int)
    noisy = lambda sd: np.clip(truth + rng.normal(0, sd, n), 0.02, 0.98)
    df = pd.DataFrame({"season": np.repeat(np.arange(2012, 2022), n // 10), "week": np.tile(np.arange(1, 21), n // 20), "y": y,
                       "elo": np.full(n, 0.5), "elo_lr": noisy(0.01), "lr": truth, "gbm": noisy(0.12), "ensemble": noisy(0.12)})
    chosen, reason = B.choose(df)
    # lr is best but elo_lr is statistically indistinguishable, so the rule must fall back to elo_lr.
    # The pre-audit implementation never compared lr with elo_lr (no precomputed pair) and returned "lr".
    assert chosen == "elo_lr", reason


# ---------- reproducibility ----------
@needs_data
def test_post_audit_predictions_reproduce_exactly():
    from backend.reproduce import reproduce
    d = reproduce()
    assert not (d.status == "MISMATCH").any()
    snaps = pd.read_parquet(ROOT / "data" / "archive" / "feature_snapshots.parquet")
    post = d[d.model_version.str.count("-") == 2]          # versions with a training-data hash
    assert len(post) and (post.status == "reproduced").all()
    assert set(post.game_id) <= set(snaps.game_id)


@needs_data
def test_model_version_changes_when_training_data_changes():
    from backend.predict import model_version
    from evaluation.backtest import load
    from models.zoo import CORE, LR
    tr = load()
    tr = tr[tr.season <= 2020]
    m = LR(CORE, "lr", "", grid=(0.01,))
    v1 = model_version("lr", m, tr, 0.01)
    v2 = model_version("lr", m, tr.iloc[:-1], 0.01)
    assert v1 != v2 and v1.split("-")[1] == v2.split("-")[1]   # same spec, different data


# ---------- dashboard shows what the database holds ----------
@needs_data
def test_dashboard_matches_database():
    d = json.loads((ROOT / "app" / "dist" / "dashboard_data.json").read_text())
    arch = pd.read_parquet(ROOT / "data" / "archive" / "predictions.parquet")
    latest = arch.sort_values("revision").groupby("game_id").tail(1).set_index("game_id")
    rep = json.loads((ROOT / "reports" / "backtest_latest.json").read_text())
    for p in d["predictions"]:
        a = latest.loc[p["game_id"]]
        assert abs(a.p_home - p["p_home"]) < 1e-4 and a.model_version == p["model_version"] and a.confidence == p["confidence"]
    lb = {r["model"]: r["log_loss"] for r in rep["leaderboard"]}
    for r in d["model"]["leaderboard"]:
        assert abs(r["log_loss"] - lb[r["model"]]) < 1e-5
    g = pd.read_parquet(CLEAN / "games.parquet")
    g = g[(g.season == d["meta"]["season"]) & g.completed]
    for t in d["teams"]:
        w = ((g.home_fr == t["team"]) & (g.result > 0)).sum() + ((g.away_fr == t["team"]) & (g.result < 0)).sum()
        ties = ((g.home_fr == t["team"]) | (g.away_fr == t["team"])) & (g.result == 0)
        assert t["wins"] == w and t["ties"] == ties.sum()
    # header shows the model that made the upcoming predictions
    assert {p["model_version"] for p in d["predictions"]} == {d["meta"]["model"]["version"]}
    # finished games leave the upcoming list and are scored with the last prediction made BEFORE kickoff
    done = set(g.game_id)
    assert not done & {p["game_id"] for p in d["predictions"]}
    for f in d["archive"]["finals"]:
        assert f["game_id"] in done
        pre = arch[(arch.game_id == f["game_id"]) & (pd.to_datetime(arch.prediction_ts, utc=True) < pd.Timestamp(f["kickoff_utc"]))]
        assert f["revision"] == pre.revision.max() and abs(f["p_home"] - pre.sort_values("revision").p_home.iloc[-1]) < 1e-4
    # headline must be the as-deployed track record, and the page must not claim to be live
    assert "as_deployed" in {r["model"] for r in d["model"]["leaderboard"]}
    html = (ROOT / "app" / "dist" / "index.html").read_text()
    assert "feeds fresh" not in html and "90% interval" not in html


@needs_data
def test_freshness_is_judged_from_content():
    q = json.loads((ROOT / "reports" / "data_quality.json").read_text())
    feeds = {c["feed"].split(" week")[0] for c in q["content_freshness"]}
    assert {"results", "injury report", "depth charts"} <= feeds
    cov = {c["season"]: c["injuries"] for c in q["coverage"]}
    assert cov[2012] == 0.0                                       # was reported as covered


# ---------- regularisation strength (fix 2026-10-23) ----------
@needs_data
def test_single_value_grid_uses_that_C_and_matches_tuned_path():
    """A fixed-C fit must use the C it was given (it used to fall back to 0.1), and with a
    validation season it must follow the tuned model's path (refit on train + validation)."""
    from evaluation.backtest import load
    from models.zoo import CORE, LR
    df = load()
    tr, va, te = df[df.season <= 2022], df[df.season == 2023], df[df.season == 2024]
    tuned = LR(CORE, "lr", "").fit(tr, va)
    fixed = LR(CORE, "fixed", "", grid=(tuned.C,)).fit(tr, va)
    assert fixed.model.steps[2][1].C == tuned.C
    assert np.allclose(fixed.predict(te), tuned.predict(te))
    assert LR(CORE, "x", "", grid=(0.003,)).fit(tr).model.steps[2][1].C == 0.003
    with pytest.raises(ValueError):
        LR(CORE, "x", "").fit(tr)


@needs_data
def test_registered_model_matches_its_metadata():
    import pickle
    a = pd.read_parquet(ROOT / "data" / "archive" / "predictions.parquet")
    v = a.sort_values("prediction_ts").model_version.iloc[-1]
    meta = json.loads((ROOT / "models" / "registry" / v / "meta.json").read_text())
    with open(ROOT / "models" / "registry" / v / "models.pkl", "rb") as f:
        lr = pickle.load(f)["lr"]
    assert lr.model.steps[2][1].C == meta["lr_C"]

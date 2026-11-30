"""Production inference for upcoming games + append-only prediction archive.

1. Fit the promoted model (chosen by the backtest selection rule) on all games completed
   before the prediction timestamp; also fit Elo/GBM/ensemble for comparison.
2. For every unplayed game in the current and next week: probabilities, a bootstrap interval,
   model disagreement, a data-completeness check, a confidence label, factor attributions,
   and scenario simulations (QB out, neutral site, equal rest).
3. Append every prediction to data/archive/predictions.parquet (never overwritten). A new run
   for an unchanged feature snapshot + model version is skipped; changed inputs get a new revision.
"""
from __future__ import annotations

import hashlib
import json
import logging
import pickle
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from evaluation.backtest import FIRST_TRAIN, load as load_completed
from features.build import qb_rating_now
from models.zoo import CORE, GBM, GROUPS, LR, Stack, add_derived, logit
from pipelines.ingest import ROOT, latest_path
from pipelines.teams import TEAMS

FEAT = ROOT / "data" / "features" / "game_features.parquet"
ARCHIVE = ROOT / "data" / "archive" / "predictions.parquet"
REGISTRY = ROOT / "models" / "registry"
REPORTS = ROOT / "reports"
log = logging.getLogger("predict")

# Audit fix: Elo, results, efficiency and form are highly collinear (|r| up to 0.95) and individual
# coefficients flip sign across bootstrap refits, so they are reported as one "team strength" block.
BLOCKS = {"strength": ["elo", "efficiency", "results", "form"], "qb": ["qb"], "st_turnovers": ["st_turnovers"],
          "situational": ["situational"]}
BLOCK_LABEL = {"strength": "Team strength (Elo, efficiency, results, form)", "qb": "Starting quarterback",
               "st_turnovers": "Special teams, turnovers & sacks", "situational": "Venue, rest & travel"}
GROUP_LABEL = {"elo": "Elo rating", "efficiency": "Play-by-play efficiency (EPA/success)", "results": "Results & point differential",
               "form": "Recent form", "qb": "Starting quarterback", "st_turnovers": "Special teams, turnovers & sacks",
               "situational": "Venue, rest & travel"}


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def describe_group(g: str, r: pd.Series) -> str:
    """Human-readable statement of the actual inputs behind a factor."""
    H, A = r.home_team, r.away_team
    if g == "strength":
        return (f"Elo {H} {r.elo_home:.0f} vs {A} {r.elo_away:.0f}; net EPA/play {H} {r.home_off_epa - r.home_def_epa:+.3f} "
                f"vs {A} {r.away_off_epa - r.away_def_epa:+.3f}; weighted point diff {r.home_pt_diff:+.1f} vs {r.away_pt_diff:+.1f}")
    if g == "elo":
        return f"Elo {H} {r.elo_home:.0f} vs {A} {r.elo_away:.0f}"
    if g == "efficiency":
        return (f"Net EPA/play {H} {r.home_off_epa - r.home_def_epa:+.3f} vs {A} {r.away_off_epa - r.away_def_epa:+.3f}; "
                f"pass matchup edge {r.d_m_pass:+.3f}")
    if g == "results":
        return f"Weighted point diff/game {H} {r.home_pt_diff:+.1f} vs {A} {r.away_pt_diff:+.1f}"
    if g == "form":
        return f"Short-window net EPA {H} {r.home_off_epa_form - r.home_def_epa_form:+.3f} vs {A} {r.away_off_epa_form - r.away_def_epa_form:+.3f}"
    if g == "qb":
        return f"QB EPA/dropback rating {r.home_qb_name} {r.home_qb_rating:+.3f} vs {r.away_qb_name} {r.away_qb_rating:+.3f}"
    if g == "st_turnovers":
        return f"Special-teams EPA/game {H} {r.home_st_epa:+.2f} vs {A} {r.away_st_epa:+.2f}; giveaway rate {H} {r.home_off_to_rate:.3f} vs {A} {r.away_off_to_rate:.3f}"
    if g == "situational":
        bits = ["neutral site" if r.home == 0 else f"{H} at home"]
        if r.rest_diff:
            bits.append(f"rest {r.home_rest:.0f}d vs {r.away_rest:.0f}d")
        if r.home == 1 and not np.isnan(r.travel_miles):
            bits.append(f"{A} travels {r.travel_miles:,.0f} mi ({r.tz_shift:+.0f}h)")
        if r.div_game:
            bits.append("divisional")
        return ", ".join(bits)
    return g


def block_effects(model: LR, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, float]:
    """Per-block effect in probability points: p(full) − p(block held at the training-average game).
    Returns (effects[n_games, n_blocks], logit contributions, baseline probability)."""
    contrib = model.contributions(X)
    lr = model.model.steps[2][1]
    full = lr.intercept_[0] + contrib.sum(axis=1).values
    eff, lg = [], []
    for b, groups in BLOCKS.items():
        gc = contrib[[c for g in groups for c in GROUPS[g]]].sum(axis=1).values
        eff.append(100 * (sigmoid(full) - sigmoid(full - gc)))
        lg.append(gc)
    return np.array(eff).T, np.array(lg).T, float(sigmoid(lr.intercept_[0]))


def bootstrap(train: pd.DataFrame, X: pd.DataFrame, C: float, n=40, seed=3):
    """Week-block bootstrap refits of the production specification.

    Returns the 5–95% range of P(home) (estimation uncertainty only — not outcome uncertainty) and
    the 5–95% range of every explanation block's effect, so unstable explanations can be flagged."""
    rng = np.random.default_rng(seed)
    blocks = (train.season.astype(str) + "-" + train.week.astype(str)).values
    ub = np.unique(blocks)
    idx_by = {b: np.where(blocks == b)[0] for b in ub}
    preds, effs = [], []
    for _ in range(n):
        rows = np.concatenate([idx_by[b] for b in rng.choice(ub, len(ub))])
        m = LR(CORE, "boot", "", grid=(C,)).fit(train.iloc[rows])
        preds.append(m.predict(X))
        effs.append(block_effects(m, X)[0])
    P, E = np.array(preds), np.array(effs)
    return np.percentile(P, [5, 95], axis=0).T, np.percentile(E, 5, axis=0), np.percentile(E, 95, axis=0)


def _hash(*parts) -> str:
    h = hashlib.sha1()
    for p in parts:
        h.update(p if isinstance(p, bytes) else str(p).encode())
    return h.hexdigest()[:8]


def model_version(prod: str, lr: LR, train: pd.DataFrame, C: float) -> str:
    """Version = what was fit, not when: spec hash (code + features + C) and training-data hash.
    Audit fix: the old version string ignored the training data, so a refresh that refit the
    model on new games kept the same version and the registry held a different model."""
    code = b"".join(p.read_bytes() for p in sorted((ROOT / "models").glob("*.py")) + [ROOT / "features" / "build.py"])
    spec = _hash(code, C, ",".join(lr.features))
    X = train[lr.features].round(8).to_numpy(dtype=float)
    data = _hash(np.nan_to_num(X, nan=-9e9).tobytes(), train.y.to_numpy().tobytes(), ",".join(train.game_id))
    return f"{prod}-{spec}-{data}"


SNAPSHOTS = ROOT / "data" / "archive" / "feature_snapshots.parquet"
SNAPSHOT_COLS = ["p_home_elo", "p_home_mkt", "travel_miles", "temp", "wind", "dome"]


def persist_snapshots(up: pd.DataFrame, features: list[str], now) -> int:
    """Append the exact model-input rows behind each prediction (append-only, keyed by snapshot id)."""
    cols = list(dict.fromkeys(["feature_snapshot_id", "game_id"] + features + SNAPSHOT_COLS))
    new = up[cols].copy()
    new["captured_at"] = now.isoformat(timespec="seconds")
    if SNAPSHOTS.exists():
        old = pd.read_parquet(SNAPSHOTS)
        new = new[~new.feature_snapshot_id.isin(old.feature_snapshot_id)]
        if new.empty:
            return 0
        new = pd.concat([old, new], ignore_index=True)
    tmp = SNAPSHOTS.with_suffix(".tmp.parquet")
    new.to_parquet(tmp, index=False)
    tmp.replace(SNAPSHOTS)
    return len(new)


def depth_chart_qbs() -> pd.DataFrame:
    p = latest_path("nflverse_depth_charts", "depth_charts_2026.parquet")
    dc = pd.read_parquet(p)
    snap = dc[dc.dt == dc.dt.max()]
    q = snap[snap.pos_abb == "QB"].sort_values(["team", "pos_rank"])
    q.attrs["as_of"] = str(dc.dt.max())
    return q


def run(now: datetime | None = None) -> dict:
    now = now or datetime.now(timezone.utc)
    bt_rep = json.loads((REPORTS / "backtest_latest.json").read_text())
    prod = bt_rep["selection"]["production_model"]
    C = float(bt_rep["meta"]["lr_C"][max(bt_rep["meta"]["lr_C"], key=int)])

    feats = add_derived(pd.read_parquet(FEAT))
    train = load_completed()
    train = train[train.season >= FIRST_TRAIN]
    cur_season = int(feats.season.max())
    upcoming = feats[(~feats.completed) & (feats.season == cur_season)]
    next_weeks = sorted(upcoming.week.unique())[:2]
    up = upcoming[upcoming.week.isin(next_weeks)].copy().reset_index(drop=True)
    official_week = next_weeks[0]

    # ---- fit models on everything completed before `now` ----
    lr = LR(CORE, "lr", "Logistic regression", grid=(C,)).fit(train)
    gbm = GBM(CORE).fit(train[train.season < cur_season - 1], train[train.season == cur_season - 1])
    bt = pd.read_parquet(ROOT / "data" / "archive" / "backtest" / "latest.parquet")
    ens = Stack(["elo", "lr", "gbm"], "ensemble", "Stacked ensemble").fit_oos(bt)
    preds = pd.DataFrame({"lr": lr.predict(up), "elo": up.p_home_elo.values, "gbm": gbm.predict(up)})
    preds["ensemble"] = ens.predict_from(preds)
    preds["market"] = up.p_home_mkt.values
    p_main = preds[prod].values if prod in preds else preds.lr.values

    version = model_version(prod, lr, train, C)
    REGISTRY.mkdir(parents=True, exist_ok=True)
    vdir = REGISTRY / version
    if not vdir.exists():               # same version => byte-identical spec and training data => same model
        vdir.mkdir()
        with open(vdir / "models.pkl", "wb") as f:
            pickle.dump({"lr": lr, "gbm": gbm, "ensemble": ens}, f)
        (vdir / "meta.json").write_text(json.dumps({
            "version": version, "production_model": prod, "trained_at": now.isoformat(timespec="seconds"),
            "train_seasons": [int(train.season.min()), int(train.season.max())], "train_rows": len(train),
            "train_through": str(train.kickoff_utc.max()), "lr_C": C, "features": lr.features,
            "gbm_params": gbm.params, "ensemble_weights": ens.weights(),
            "backtest_run": bt_rep["run_id"], "selection_reason": bt_rep["selection"]["reason"]}, indent=1))
    persist_snapshots(up, lr.features, now)

    interval, eff_lo, eff_hi = bootstrap(train, up, C)
    eff, eff_logit, base_p = block_effects(lr, up)
    attr = []
    for i in up.index:
        row = []
        for j, b in enumerate(BLOCKS):
            row.append({"group": b, "label": BLOCK_LABEL[b], "effect_pp": float(eff[i, j]), "logit": float(eff_logit[i, j]),
                        "lo_pp": float(eff_lo[i, j]), "hi_pp": float(eff_hi[i, j]),
                        "stable": bool(np.sign(eff_lo[i, j]) == np.sign(eff_hi[i, j]) and abs(eff[i, j]) >= 0.5),
                        "detail": describe_group(b, up.loc[i])})
        attr.append(sorted(row, key=lambda e: -abs(e["effect_pp"])))

    # ---- scenarios (explicit, model-based; labelled as simulations) ----
    dc = depth_chart_qbs()
    qbs_needed = set(dc.gsis_id.dropna())
    ratings = qb_rating_now(pd.read_parquet(ROOT / "data" / "clean" / "qb_game.parquet"),
                            pd.read_parquet(ROOT / "data" / "clean" / "games.parquet"), list(qbs_needed),
                            pd.Timestamp(now))

    def backup_for(team_code: str, starter_id: str):
        cand = dc[(dc.team == team_code) & (dc.gsis_id != starter_id)]
        if cand.empty:
            return None, None
        b = cand.iloc[0]
        return b.player_name, ratings.get(b.gsis_id, -0.10)

    scen_rows = []
    for i, r in up.iterrows():
        sc = []
        for side, sign in (("home", 1), ("away", -1)):
            team = r[f"{side}_team"]
            name, rating = backup_for(team, r[f"{side}_qb_id"])
            if name is None:
                continue
            x = up.loc[[i]].copy()
            delta = rating - r[f"{side}_qb_rating"]
            x["d_qb_rating"] += sign * delta
            x["d_qb_vs_team"] += sign * delta
            x["d_qb_change"] += -sign * (1 - np.nan_to_num(r[f"{side}_qb_change"]))
            sc.append({"id": f"{side}_qb_out", "label": f"{r[f'{side}_qb_name']} unavailable → {name} starts",
                       "method": "Replace listed starter's QB rating with the depth-chart backup's leak-free rating "
                                 "(EW EPA/dropback shrunk to replacement level); set QB-change flag; re-score production logistic model.",
                       "p_home": float(lr.predict(x)[0])})
        x = up.loc[[i]].copy()
        x[["home", "travel_k", "tz_shift"]] = [0, np.nan, np.nan]
        sc.append({"id": "neutral", "label": "Neutral site", "method": "home=0, travel/time-zone unknown (imputed to training median)",
                   "p_home": float(lr.predict(x)[0])})
        x = up.loc[[i]].copy()
        x[["rest_diff", "home_bye", "away_bye", "home_short", "away_short"]] = 0
        sc.append({"id": "equal_rest", "label": "Equal rest (no bye/short week)", "method": "rest features zeroed",
                   "p_home": float(lr.predict(x)[0])})
        scen_rows.append(sc)

    # ---- data completeness & confidence ----
    qb1 = dc.groupby("team").head(1).set_index("team")
    tiers = bt_rep["confidence_tiers"]["thresholds"]
    recs = []
    for i, r in up.iterrows():
        flags = []
        if r.week != official_week:
            flags.append("Provisional: next week's game — prior week not yet played, injury report not out")
        if not r.home_inj_reported or not r.away_inj_reported:
            flags.append("Injury report not yet published for " + ", ".join(
                [t for t, ok in ((r.home_team, r.home_inj_reported), (r.away_team, r.away_inj_reported)) if not ok]))
        for side in ("home", "away"):
            t = r[f"{side}_team"]
            if t in qb1.index and isinstance(r[f"{side}_qb_id"], str) and qb1.loc[t, "gsis_id"] != r[f"{side}_qb_id"]:
                flags.append(f"QB conflict: schedule lists {r[f'{side}_qb_name']} but {t} depth chart QB1 is {qb1.loc[t, 'player_name']}")
        if np.isnan(r.p_home_mkt):
            flags.append("No market line yet")
        width = interval[i, 1] - interval[i, 0]
        spread = float(preds.loc[i, ["lr", "elo", "gbm", "ensemble"]].std())
        # confidence in the *estimate* (not in the outcome). Audit fix: tiers come from backtest quantiles
        # of model disagreement, which the backtest shows predicts excess error; QB conflicts downgrade.
        tier = 0 if spread <= tiers["q50"] else 1 if spread <= tiers["q75"] else 2
        tier += int(any(f.startswith("QB conflict") for f in flags))  # starter itself uncertain
        if r.week != official_week:
            tier = max(tier, 1)                                      # provisional caps at Medium
        conf = ["High", "Medium", "Low"][min(tier, 2)]
        pm = float(p_main[i])
        recs.append({
            "game_id": r.game_id, "season": int(r.season), "week": int(r.week), "kickoff_utc": r.kickoff_utc.isoformat(),
            "home_team": r.home_team, "away_team": r.away_team, "status": "official" if r.week == official_week else "provisional",
            "model_version": version, "model_name": prod, "prediction_ts": now.isoformat(timespec="seconds"),
            "p_home": pm, "p_away": 1 - pm, "predicted_winner": r.home_team if pm >= 0.5 else r.away_team,
            "p_lo": float(interval[i, 0]), "p_hi": float(interval[i, 1]), "model_spread": spread, "confidence": conf,
            "p_lr": float(preds.lr[i]), "p_elo": float(preds.elo[i]), "p_gbm": float(preds.gbm[i]),
            "p_ensemble": float(preds.ensemble[i]), "p_market": None if np.isnan(r.p_home_mkt) else float(r.p_home_mkt),
            "feature_snapshot_id": r.feature_snapshot_id,
            "inputs_json": json.dumps({"home_qb": r.home_qb_name, "away_qb": r.away_qb_name,
                                       "home_qb_rating": round(r.home_qb_rating, 4), "away_qb_rating": round(r.away_qb_rating, 4),
                                       "home_inj_reported": int(r.home_inj_reported), "away_inj_reported": int(r.away_inj_reported),
                                       "home_inj_off": r.home_inj_off, "home_inj_def": r.home_inj_def,
                                       "away_inj_off": r.away_inj_off, "away_inj_def": r.away_inj_def,
                                       "spread_line": r.spread_line, "home_ml": r.home_moneyline, "away_ml": r.away_moneyline,
                                       "elo_home": round(r.elo_home, 1), "elo_away": round(r.elo_away, 1)}, default=float),
            "flags_json": json.dumps(flags), "factors_json": json.dumps(attr[i]), "baseline_p": base_p,
            "scenarios_json": json.dumps(scen_rows[i]),
        })
    new = pd.DataFrame(recs)
    new["prediction_id"] = [hashlib.sha1(f"{g}|{v}|{s}".encode()).hexdigest()[:16]
                            for g, v, s in zip(new.game_id, new.model_version, new.feature_snapshot_id)]
    archived = 0
    if ARCHIVE.exists():
        old = pd.read_parquet(ARCHIVE)
        fresh = new[~new.prediction_id.isin(old.prediction_id)]
        rev = old.groupby("game_id").size()
        fresh = fresh.assign(revision=[int(rev.get(g, 0)) + 1 for g in fresh.game_id])
        allp = pd.concat([old, fresh], ignore_index=True)
        archived = len(fresh)
    else:
        allp = new.assign(revision=1)
        archived = len(allp)
    allp["revision"] = allp.revision.astype(int)
    if archived:                                   # nothing new -> leave the archive file untouched
        tmp = ARCHIVE.with_suffix(".tmp.parquet")
        allp.to_parquet(tmp, index=False)
        tmp.replace(ARCHIVE)
    return {"version": version, "official_week": int(official_week), "games": len(new), "archived_new": archived,
            "depth_chart_as_of": dc.attrs.get("as_of")}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print(run())

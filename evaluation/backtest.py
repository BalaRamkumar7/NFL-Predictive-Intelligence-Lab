"""Chronological walk-forward backtest.

For each test season S:
  train      = seasons [FIRST_TRAIN, S-2]
  validation = season S-1   (hyperparameters, GBM calibration)
  test       = completed games of season S, predicted from pregame features only
Stacking/blending weights for season S are fit only on out-of-sample predictions from seasons < S.

Writes data/archive/backtest/<run_id>.parquet and reports/backtest_<run_id>.json (+ latest copies).
"""
from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from evaluation import metrics as M
from models.zoo import CORE, GBM, LR, Stack, add_derived, base_models
from pipelines.ingest import ROOT

FEAT = ROOT / "data" / "features" / "game_features.parquet"
ARCH = ROOT / "data" / "archive" / "backtest"
REPORTS = ROOT / "reports"
FIRST_TRAIN, FIRST_TEST, FIRST_STACK, FIRST_INJ_TRAIN = 2005, 2010, 2012, 2013   # snap counts (injury weights) start 2013
HEADLINE = (2012, 2026)
log = logging.getLogger("backtest")


def load() -> pd.DataFrame:
    f = add_derived(pd.read_parquet(FEAT))
    f = f[(f.season >= FIRST_TRAIN) & f.completed & (f.home_win != 0.5)].copy()   # ties excluded (n≈10)
    f["y"] = f.home_win.astype(int)
    return f.reset_index(drop=True)


def run_id() -> str:
    h = hashlib.sha1()
    for p in sorted((ROOT / "models").glob("*.py")) + sorted((ROOT / "features").glob("*.py")) + [FEAT]:
        h.update(p.read_bytes())
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M") + "_" + h.hexdigest()[:8]


def walk_forward(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    seasons = sorted(df.season.unique())
    rows, meta = [], {"lr_C": {}, "gbm_params": {}, "stack_weights": {}, "blend_weights": {}}
    ablation_groups = [g for g in CORE if g != "situational"]
    for S in [s for s in seasons if s >= FIRST_TEST]:
        tr, va, te = df[df.season <= S - 2], df[df.season == S - 1], df[df.season == S]
        out = te[["game_id", "season", "week", "y", "home_fr", "away_fr", "home"]].copy()
        for m in base_models(include_injuries=S >= FIRST_INJ_TRAIN + 2):
            if m.name == "lr_inj":
                m.fit(tr[tr.season >= FIRST_INJ_TRAIN], va)
            else:
                m.fit(tr, va)
            out[m.name] = m.predict(te)
            if m.name == "lr":
                meta["lr_C"][int(S)] = m.C
            if m.name == "gbm":
                meta["gbm_params"][int(S)] = m.params
        # ablations (logistic regression): drop one group, and an oracle-weather ceiling check
        if S >= FIRST_STACK:
            for g in ablation_groups:
                out[f"abl_drop_{g}"] = LR([x for x in CORE if x != g], f"drop_{g}", "", grid=(meta["lr_C"][int(S)],)).fit(tr, va).predict(te)
            out["abl_weather_oracle"] = LR(CORE + ["weather_oracle"], "wx", "", grid=(meta["lr_C"][int(S)],)).fit(tr, va).predict(te)
            # information-set sensitivity: an early-week forecaster only knows last game's starter
            wed = lambda d: d.assign(d_qb_rating=d.d_qb_rating_prevstart, d_qb_vs_team=d.d_qb_vs_team_prevstart, d_qb_change=0.0)
            out["abl_info_prev_starter"] = LR(CORE, "wed", "", grid=(meta["lr_C"][int(S)],)).fit(wed(tr), wed(va)).predict(wed(te))
            out["abl_with_market"] = LR(CORE + ["market"], "mk", "", grid=(meta["lr_C"][int(S)],)).fit(
                tr.dropna(subset=["mkt_logit"]), va.dropna(subset=["mkt_logit"])).predict(te.fillna({"mkt_logit": 0.0}))
        rows.append(out)
        log.info("season %s done (%d games)", S, len(te))
    bt = pd.concat(rows, ignore_index=True)

    # stacking: fit on OOS predictions of earlier seasons only
    bt["ensemble"] = np.nan
    bt["model_plus_market"] = np.nan
    for S in sorted(bt.season.unique()):
        if S < FIRST_STACK:
            continue
        past, cur = bt[bt.season < S], bt.season == S
        ens = Stack(["elo", "lr", "gbm"], "ensemble", "Stacked ensemble").fit_oos(past)
        bt.loc[cur, "ensemble"] = ens.predict_from(bt[cur])
        meta["stack_weights"][int(S)] = ens.weights()
        past_m = bt[(bt.season < S) & bt.ensemble.notna() & bt.market.notna()]
        if len(past_m) > 200:
            bl = Stack(["ensemble", "market"], "model_plus_market", "Model + market blend").fit_oos(past_m)
            mask = cur & bt.market.notna()
            bt.loc[mask, "model_plus_market"] = bl.predict_from(bt[mask])
            meta["blend_weights"][int(S)] = bl.weights()
    bt, meta["as_deployed_picks"] = as_deployed(bt)
    return bt, meta


SELECTION_ORDER = ["elo", "elo_lr", "lr", "gbm", "ensemble"]           # simplest -> most complex


def choose(past: pd.DataFrame) -> tuple[str, str]:
    """The promotion rule, applied to whatever out-of-sample history is given."""
    lb = {m: float(M.log_loss_vec(past.y, past[m]).mean()) for m in SELECTION_ORDER}
    best = min(lb, key=lb.get)
    for simpler in SELECTION_ORDER[: SELECTION_ORDER.index(best)]:
        c = M.block_bootstrap_diff(past, best, simpler, n_boot=1000)
        if c["ci_hi"] >= 0:
            return simpler, f"{best} not significantly better than simpler {simpler} (Δ CI includes 0)"
    return best, f"{best} has the lowest log loss and beats every simpler candidate"


def as_deployed(bt: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Audit fix for hindsight selection: for each season S the system uses the model the promotion
    rule would have picked from out-of-sample results of seasons < S only. Its predictions form the
    honest 'as deployed' track record."""
    bt = bt.copy()
    bt["as_deployed"] = np.nan
    picks = {}
    for S in sorted(bt.season.unique()):
        past = bt[(bt.season < S) & (bt.season >= FIRST_STACK)].dropna(subset=SELECTION_ORDER)
        if past.season.nunique() < 2:
            continue
        m, _ = choose(past)
        picks[int(S)] = m
        cur = bt.season == S
        bt.loc[cur, "as_deployed"] = bt.loc[cur, m]
    return bt, picks


MODEL_LABELS = {
    "as_deployed": ("As deployed (rule applied to past seasons only)", "selected"),
    "home_rate": ("Home-field only", "baseline"), "record_pd": ("Record + point diff", "baseline"),
    "elo": ("Elo (538-style)", "rating"), "elo_lr": ("Elo + situational", "logistic"),
    "lr": ("Logistic regression", "logistic"), "lr_inj": ("Logistic + injury report", "logistic"),
    "gbm": ("LightGBM (calibrated)", "tree"), "ensemble": ("Stacked ensemble", "ensemble"),
    "market": ("Market benchmark", "benchmark"), "model_plus_market": ("Ensemble + market blend", "benchmark-assisted"),
}


def evaluate(bt: pd.DataFrame, meta: dict) -> dict:
    lo, hi = HEADLINE
    w = bt[(bt.season >= lo) & (bt.season <= hi)]
    models = [m for m in MODEL_LABELS if m in bt]
    common = w.dropna(subset=["market", "ensemble", "model_plus_market", "as_deployed"])  # identical game set for all models
    rep = {"window": [int(common.season.min()), int(common.season.max())], "n_common": len(common), "leaderboard": [], "per_season": [], "calibration": {},
           "bands": {}, "comparisons": [], "ablations": [], "splits": {}, "by_team": [], "meta": meta}
    for m in models:
        d = common.dropna(subset=[m])          # lr_inj only exists from 2014 -> smaller n, flagged in UI
        s = M.summary(d.y, d[m])
        rep["leaderboard"].append({"model": m, "label": MODEL_LABELS[m][0], "family": MODEL_LABELS[m][1],
                                   "first_season": int(d.season.min()), **s})
        rep["calibration"][m] = M.calibration_table(d.y, d[m]).round(4).to_dict("records")
        rep["bands"][m] = M.confidence_band_accuracy(d.y, d[m]).round(4).to_dict("records")
    for S, d in bt.groupby("season"):
        for m in models:
            dd = d.dropna(subset=[m])
            if len(dd):
                s = M.summary(dd.y, dd[m])
                rep["per_season"].append({"season": int(S), "model": m, **{k: round(v, 5) for k, v in s.items()}})
    pairs = [("as_deployed", "elo"), ("as_deployed", "market"), ("lr", "elo"), ("gbm", "lr"), ("ensemble", "elo"), ("ensemble", "lr"), ("ensemble", "market"),
             ("model_plus_market", "market"), ("elo", "home_rate"), ("lr", "record_pd")]
    for a, b in pairs:
        for met in ("log_loss", "brier"):
            r = M.block_bootstrap_diff(common, a, b, met)
            rep["comparisons"].append({"a": a, "b": b, "metric": met, **{k: round(v, 5) for k, v in r.items()}})
    # injury model vs same-season LR (2014+ where it exists)
    inj = w.dropna(subset=["lr_inj"])
    if len(inj):
        r = M.block_bootstrap_diff(inj, "lr_inj", "lr")
        rep["comparisons"].append({"a": "lr_inj", "b": "lr", "metric": "log_loss", "n": len(inj),
                                   **{k: round(v, 5) for k, v in r.items()}})
    # ablations: Δ log loss vs full LR (positive = removing the group hurts = group adds value)
    base_ll = M.log_loss_vec(w.y, w.lr)
    for c in [c for c in bt.columns if c.startswith("abl_")]:
        dd = w.dropna(subset=[c])
        diff = M.block_bootstrap_diff(dd.assign(full=dd.lr), c, "full")
        rep["ablations"].append({"variant": c.replace("abl_", ""), "n": len(dd), **{k: round(v, 5) for k, v in diff.items()}})
    # splits for the production candidate and benchmarks
    for m in ["ensemble", "lr", "elo", "market"]:
        d = common
        fav_home = d[m] >= 0.5
        rep["splits"][m] = {
            "home_favourite": M.summary(d.y[fav_home], d[m][fav_home]),
            "away_favourite": M.summary(d.y[~fav_home], d[m][~fav_home]),
            "neutral_site": M.summary(d.y[d.home == 0], d[m][d.home == 0]) if (d.home == 0).sum() > 20 else None,
            "early_season_wk1_4": M.summary(d.y[d.week <= 4], d[m][d.week <= 4]),
            "mid_late_wk5plus": M.summary(d.y[d.week > 4], d[m][d.week > 4]),
        }
    for team in sorted(set(common.home_fr) | set(common.away_fr)):
        d = common[(common.home_fr == team) | (common.away_fr == team)]
        rep["by_team"].append({"team": team, "n": len(d),
                               **{f"ll_{m}": float(M.log_loss_vec(d.y, d[m]).mean()) for m in ["ensemble", "market"]},
                               **{f"acc_{m}": float(((d[m] >= .5) == (d.y == 1)).mean()) for m in ["ensemble", "market"]}})
    spread = common[["lr", "elo", "gbm", "ensemble"]].std(axis=1)
    q50, q75 = float(spread.quantile(.5)), float(spread.quantile(.75))
    tier = np.where(spread <= q50, "High", np.where(spread <= q75, "Medium", "Low"))
    rep["confidence_tiers"] = {"thresholds": {"q50": q50, "q75": q75}, "definition": "std of logistic/Elo/LightGBM/ensemble probabilities; quantiles of the backtest distribution",
                               "tiers": [{"tier": t, **M.summary(common.y[tier == t], common.lr[tier == t]),
                                          "market_log_loss": float(M.log_loss_vec(common.y[tier == t], common.market[tier == t]).mean())}
                                         for t in ["High", "Medium", "Low"]]}
    rep["selection"] = select_production(bt)
    rep["selection"]["as_deployed_picks"] = meta["as_deployed_picks"]
    return rep


def select_production(bt: pd.DataFrame) -> dict:
    """Promotion rule for the *next* season, applied to all out-of-sample history (seasons >= FIRST_STACK):
    lowest log loss, unless a simpler candidate is statistically indistinguishable (week-block bootstrap
    95% CI of the log-loss gap includes 0). Audit fix: every simpler candidate is now actually tested;
    the old version skipped pairs that had not been precomputed (e.g. elo_lr)."""
    past = bt[bt.season >= FIRST_STACK].dropna(subset=SELECTION_ORDER)
    chosen, reason = choose(past)
    return {"production_model": chosen, "reason": reason,
            "candidates": {m: float(M.log_loss_vec(past.y, past[m]).mean()) for m in SELECTION_ORDER}}


def main() -> dict:
    ARCH.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    df = load()
    rid = run_id()
    bt, meta = walk_forward(df)
    bt["run_id"] = rid
    bt.to_parquet(ARCH / f"{rid}.parquet", index=False)
    bt.to_parquet(ARCH / "latest.parquet", index=False)
    rep = evaluate(bt, meta)
    rep["run_id"] = rid
    rep["created_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    txt = json.dumps(rep, indent=1, default=float)
    (REPORTS / f"backtest_{rid}.json").write_text(txt)
    (REPORTS / "backtest_latest.json").write_text(txt)
    return rep


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    r = main()
    print(pd.DataFrame(r["leaderboard"]).round(4).to_string(index=False))
    print(pd.DataFrame(r["comparisons"]).to_string(index=False))
    print(pd.DataFrame(r["ablations"]).to_string(index=False))
    print(r["selection"])

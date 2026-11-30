"""Hypothesis-driven trend discovery.

Each hypothesis is a pregame-observable condition x. We ask whether x predicts the outcome
*beyond* a control (by default the de-vigged market probability, which already prices team
strength, injuries and public narratives; alternatively Elo):

    logit P(y=1) = offset(logit p_control) + a + b·x

Reported per hypothesis: raw split, controlled effect b (and average marginal effect in pp),
week-block bootstrap CI, Wald p-value, Benjamini–Hochberg q-value across all tests,
the estimate in each half of the sample (persistence), and out-of-sample Δ log loss when b is
fit on 2006–2015 and applied to 2016–present.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

from models.zoo import add_derived, logit
from pipelines.ingest import ROOT
from pipelines.teams import TEAMS

FEAT = ROOT / "data" / "features" / "game_features.parquet"
OUT = ROOT / "reports" / "trends.json"
SPLIT = 2015


def fit_offset_logit(y, off, X, iters=50):
    """Newton–Raphson logistic regression with an offset. X includes the intercept column."""
    beta = np.zeros(X.shape[1])
    for _ in range(iters):
        eta = off + X @ beta
        p = 1 / (1 + np.exp(-eta))
        W = p * (1 - p)
        H = X.T @ (X * W[:, None]) + 1e-6 * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (y - p))
        beta += step
        if np.abs(step).max() < 1e-9:
            break
    eta = off + X @ beta
    p = 1 / (1 + np.exp(-eta))
    cov = np.linalg.inv(X.T @ (X * (p * (1 - p))[:, None]) + 1e-9 * np.eye(X.shape[1]))
    return beta, np.sqrt(np.diag(cov)), p


def ll(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def ame(beta_x, off, a, x):
    """Average marginal effect of moving x from 0 to 1 (binary) or by +1 SD (continuous), in pp."""
    base = 1 / (1 + np.exp(-(off + a)))
    bump = 1 / (1 + np.exp(-(off + a + beta_x)))
    return float(100 * (bump - base).mean())


def bh(pvals):
    p = np.asarray(pvals)
    n = len(p)
    order = np.argsort(p)
    q = np.empty(n)
    prev = 1.0
    for rank, i in reversed(list(enumerate(order, start=1))):
        prev = min(prev, p[i] * n / rank)
        q[i] = prev
    return q


def norm_sf(z):
    return 0.5 * math.erfc(z / math.sqrt(2))


def test(name, desc, d, x, y, off, kind="binary", control="market", note="", n_boot=400, seed=5):
    m = x.notna() & y.notna() & np.isfinite(off)
    d, x, y, off = d[m], x[m].astype(float), y[m].astype(float), off[m]
    if kind == "continuous":
        sd = x.std()
        x = (x - x.mean()) / sd
    X = np.column_stack([np.ones(len(x)), x.values])
    beta, se, _ = fit_offset_logit(y.values, off.values, X)
    z = beta[1] / se[1]
    # week-block bootstrap of b
    rng = np.random.default_rng(seed)
    blk = (d.season.astype(str) + "-" + d.week.astype(str)).values
    ub = np.unique(blk)
    idx = {b: np.where(blk == b)[0] for b in ub}
    boots = []
    for _ in range(n_boot):
        rows = np.concatenate([idx[b] for b in rng.choice(ub, len(ub))])
        b_, _, _ = fit_offset_logit(y.values[rows], off.values[rows], X[rows], iters=25)
        boots.append(b_[1])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    halves = {}
    for lab, mm in (("2006–2015", d.season <= SPLIT), (f"2016–{int(d.season.max())}", d.season > SPLIT)):
        if mm.sum() > 30 and (kind == "continuous" or x[mm].nunique() > 1):
            b_, s_, _ = fit_offset_logit(y.values[mm.values], off.values[mm.values], X[mm.values])
            halves[lab] = {"b": float(b_[1]), "se": float(s_[1]), "n": int(mm.sum())}
    # out-of-sample: fit on early half, score late half vs control-only
    tr, te = (d.season <= SPLIT).values, (d.season > SPLIT).values
    oos = None
    if tr.sum() > 50 and te.sum() > 50 and np.unique(X[tr][:, 1]).size > 1:
        b_tr, _, _ = fit_offset_logit(y.values[tr], off.values[tr], X[tr])
        p_new = 1 / (1 + np.exp(-(off.values[te] + X[te] @ b_tr)))
        b0, _, _ = fit_offset_logit(y.values[tr], off.values[tr], X[tr][:, :1])
        p_ctl = 1 / (1 + np.exp(-(off.values[te] + b0[0])))
        oos = ll(y.values[te], p_new) - ll(y.values[te], p_ctl)
    raw = None
    if kind == "binary":
        g1, g0 = y[x == 1], y[x == 0]
        raw = {"rate_x1": float(g1.mean()), "n_x1": int(len(g1)), "rate_x0": float(g0.mean()), "n_x0": int(len(g0)),
               "expected_x1": float((1 / (1 + np.exp(-off[x == 1]))).mean())}
    return {"id": name, "hypothesis": desc, "control": control, "kind": kind, "n": int(len(y)),
            "seasons": [int(d.season.min()), int(d.season.max())], "b": float(beta[1]), "se": float(se[1]),
            "ci": [float(lo), float(hi)], "p": float(2 * norm_sf(abs(z))), "ame_pp": ame(beta[1], off.values, beta[0], x.values),
            "halves": halves, "oos_dll": oos, "raw": raw, "note": note}


def classify(r):
    persist = len(r["halves"]) == 2 and all(np.sign(h["b"]) == np.sign(r["b"]) for h in r["halves"].values())
    if r["q"] < 0.10 and persist and r["oos_dll"] is not None and r["oos_dll"] < 0:
        return "Robust predictive signal"
    if r["q"] < 0.10:
        return "Statistically supported association"
    if r["p"] < 0.05:
        return "Nominal only (fails FDR)"
    return "Descriptive / not supported"


def descriptive(f: pd.DataFrame) -> dict:
    d = f[f.completed & (f.season >= 2003) & (f.game_type == "REG")]
    hn = d[d.neutral == 0]
    by = hn.groupby("season").agg(home_win=("home_win", "mean"), margin=("result", "mean"), n=("game_id", "size"),
                                 ppg=("total", "mean")).reset_index()
    mk = d.dropna(subset=["p_home_mkt"])
    fav_won = np.where(mk.p_home_mkt >= .5, mk.home_win, 1 - mk.home_win)
    up = mk.assign(fav_won=fav_won).groupby("season").fav_won.mean().rename("fav_win_rate").reset_index()
    by = by.merge(up, on="season", how="left")
    # weather: totals vs line
    w = d.dropna(subset=["wind", "total_line"]).copy()
    w["wind_bin"] = pd.cut(w.wind, [-1, 5, 10, 15, 20, 60], labels=["0–5", "6–10", "11–15", "16–20", "21+"])
    wt = w.groupby("wind_bin", observed=True).apply(lambda g: pd.Series({
        "n": len(g), "total_minus_line": (g.total - g.total_line).mean(),
        "se": (g.total - g.total_line).std() / np.sqrt(len(g))}), include_groups=False).reset_index()
    t = d.dropna(subset=["temp", "total_line"]).copy()
    t["temp_bin"] = pd.cut(t.temp, [-30, 25, 40, 55, 70, 120], labels=["≤25°F", "26–40", "41–55", "56–70", "71+"])
    tt = t.groupby("temp_bin", observed=True).apply(lambda g: pd.Series({
        "n": len(g), "total_minus_line": (g.total - g.total_line).mean(),
        "se": (g.total - g.total_line).std() / np.sqrt(len(g))}), include_groups=False).reset_index()
    # rest differential vs market residual
    mk2 = mk.assign(res=mk.home_win - mk.p_home_mkt)
    rest = mk2.groupby(mk2.rest_diff.clip(-7, 7)).agg(n=("res", "size"), residual=("res", "mean"),
                                                      sd=("res", "std")).reset_index()
    rest["se"] = rest.sd / np.sqrt(rest.n)
    return {"by_season": by.round(4).to_dict("records"), "wind_totals": wt.round(3).to_dict("records"),
            "temp_totals": tt.round(3).to_dict("records"), "rest_residual": rest.round(4).drop(columns="sd").to_dict("records")}


def run() -> dict:
    f = add_derived(pd.read_parquet(FEAT))
    d = f[f.completed & (f.season >= 2006) & (f.home_win != 0.5)].dropna(subset=["p_home_mkt"]).copy()
    d["y"] = d.home_win
    off_m = logit(d.p_home_mkt)
    off_e = d.elo_diff * math.log(10) / 400          # Elo strength without HFA
    kick_hour = d.kickoff_utc.dt.tz_convert("America/New_York").dt.hour
    fav_home = d.p_home_mkt >= .5
    y_fav = np.where(fav_home, d.y, 1 - d.y)
    off_fav = logit(np.where(fav_home, d.p_home_mkt, 1 - d.p_home_mkt))
    dome_team = d.away_team.isin({"ARI", "ATL", "DAL", "DET", "HOU", "IND", "LA", "LAC", "LV", "MIN", "NO", "STL"})
    nn = d.neutral == 0
    S = lambda s: pd.Series(s, index=d.index)

    tests = [
        test("hfa_decline", "Home-field edge (beyond team strength) is smaller since 2020", d[nn], S(d.season >= 2020)[nn],
             d.y[nn], off_e[nn], control="elo (no HFA)", note="Coefficient < 0 means the home edge shrank."),
        test("away_off_bye", "Road teams coming off a bye outperform the market", d, S(d.away_bye == 1), 1 - d.y, -off_m),
        test("home_off_bye", "Home teams coming off a bye outperform the market", d, S(d.home_bye == 1), d.y, off_m),
        test("away_short_week", "Road teams on a short week (≤5 days) underperform the market", d, S(d.away_short == 1), 1 - d.y, -off_m),
        test("west_east_early", "West-coast teams playing a 1 p.m. ET game in the East underperform the market",
             d[nn], S((d.tz_shift >= 3) & (kick_hour <= 13))[nn], 1 - d.y[nn], -off_m[nn]),
        test("div_favourite", "Favourites underperform the market in divisional games", d, S(d.div_game == 1), S(y_fav), S(off_fav)),
        test("heavy_favourite", "Heavy favourites (≥80% implied) win more often than priced (favourite–longshot bias)",
             d, S(np.where(fav_home, d.p_home_mkt, 1 - d.p_home_mkt) >= 0.8), S(y_fav), S(off_fav)),
        test("turnover_luck", "Teams with a better recent turnover margin underperform the market (turnovers regress)",
             d, d.home_to_margin - d.away_to_margin, d.y, off_m, kind="continuous"),
        test("hot_form", "Teams in better short-term form (point diff) beat the market", d, d.d_pt_diff_form, d.y, off_m, kind="continuous"),
        test("epa_vs_market", "Opponent-unadjusted net EPA edge adds information beyond the market", d, d.d_net_epa, d.y, off_m, kind="continuous"),
        test("qb_change", "A team starting a different QB than last game underperforms the market", d, d.d_qb_change, d.y, off_m, kind="continuous"),
        test("elo_vs_market", "When Elo disagrees with the market, Elo's lean carries information",
             d, S(logit(d.p_home_elo) - off_m), d.y, off_m, kind="continuous"),
        test("injury_load", "Snap-weighted injury-report losses predict results beyond the market (2013+)",
             d[d.season >= 2013], (d.d_inj_off + d.d_inj_def)[d.season >= 2013], d.y[d.season >= 2013], off_m[d.season >= 2013], kind="continuous"),
        test("primetime_home", "Home teams in prime time (8 p.m.+ ET) beat the market", d[nn], S(kick_hour >= 20)[nn], d.y[nn], off_m[nn]),
        test("dome_team_cold", "Dome teams visiting an outdoor game below 35°F underperform the market (actual temp — not pregame-legal)",
             d[nn], S(dome_team & (d.temp < 35) & (d.dome == 0))[nn], 1 - d.y[nn], -off_m[nn],
             note="Uses observed game-time temperature; a forecast-based version is needed before it could become a feature."),
        test("qb_vs_elo", "Starting-QB rating predicts results beyond Elo team strength", d, d.d_qb_rating, d.y,
             off_e + 0.0, kind="continuous", control="elo (no HFA)"),
        test("epa_vs_elo", "Net EPA/play edge predicts results beyond Elo", d, d.d_net_epa, d.y, off_e, kind="continuous", control="elo (no HFA)"),
        test("rest_vs_elo", "Rest-day advantage predicts results beyond Elo", d, d.rest_diff, d.y, off_e, kind="continuous", control="elo (no HFA)"),
        test("form_vs_elo", "Short-term form adds to Elo", d, d.d_pt_diff_form, d.y, off_e, kind="continuous", control="elo (no HFA)"),
        test("long_travel", "Road teams travelling > 2,000 miles underperform the market", d[nn], S(d.travel_miles > 2000)[nn], 1 - d.y[nn], -off_m[nn]),
    ]
    q = bh([t["p"] for t in tests])
    for t, qq in zip(tests, q):
        t["q"] = float(qq)
        t["verdict"] = classify(t)
    rank = {"Robust predictive signal": 0, "Statistically supported association": 1, "Nominal only (fails FDR)": 2,
            "Descriptive / not supported": 3}
    tests.sort(key=lambda t: (rank[t["verdict"]], t["q"]))
    out = {"tests": tests, "descriptive": descriptive(f), "n_tests": len(tests),
           "method": "Offset logistic regression vs. market (or Elo) logit; week-block bootstrap CIs (400 reps); "
                     "Benjamini–Hochberg across all tests; persistence = same sign in both halves; "
                     "OOS = fit 2006–2015, score 2016+ vs control-only."}
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1, default=float))
    return out


if __name__ == "__main__":
    r = run()
    for t in r["tests"]:
        print(f"{t['verdict'][:22]:22s} q={t['q']:.3f} p={t['p']:.4f} ame={t['ame_pp']:+.2f}pp oos={t['oos_dll'] if t['oos_dll'] is None else round(t['oos_dll'],5)} n={t['n']} {t['id']}")

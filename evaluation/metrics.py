"""Probability-forecast metrics and uncertainty for model comparison."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

EPS = 1e-12


def log_loss_vec(y, p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    y = np.asarray(y, float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def summary(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    pick = (p >= 0.5).astype(float)
    return {
        "n": int(len(y)),
        "accuracy": float((pick == y).mean()),
        "log_loss": float(log_loss_vec(y, p).mean()),
        "brier": float(((p - y) ** 2).mean()),
        "auc": float(roc_auc_score(y, p)) if len(set(y)) > 1 else float("nan"),
        "ece": ece(y, p),
    }


def calibration_table(y, p, bins=10) -> pd.DataFrame:
    y, p = np.asarray(y, float), np.asarray(p, float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    rows = []
    for b in range(bins):
        m = idx == b
        if m.sum() == 0:
            continue
        n, obs = int(m.sum()), y[m].mean()
        se = np.sqrt(max(obs * (1 - obs), 1e-4) / n)
        rows.append({"bin_lo": edges[b], "bin_hi": edges[b + 1], "n": n, "mean_pred": float(p[m].mean()),
                     "observed": float(obs), "ci_lo": float(max(0, obs - 1.96 * se)), "ci_hi": float(min(1, obs + 1.96 * se))})
    return pd.DataFrame(rows)


def ece(y, p, bins=10) -> float:
    t = calibration_table(y, p, bins)
    return float((t.n * (t.mean_pred - t.observed).abs()).sum() / t.n.sum())


def confidence_band_accuracy(y, p) -> pd.DataFrame:
    """Accuracy by strength of the favourite (max(p,1-p))."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    fav = np.maximum(p, 1 - p)
    bands = [(0.5, 0.55), (0.55, 0.6), (0.6, 0.65), (0.65, 0.7), (0.7, 0.8), (0.8, 1.0001)]
    rows = []
    for lo, hi in bands:
        m = (fav >= lo) & (fav < hi)
        if m.sum():
            correct = ((p[m] >= 0.5) == (y[m] == 1)).mean()
            rows.append({"band": f"{lo:.0%}–{min(hi,1):.0%}", "n": int(m.sum()), "accuracy": float(correct),
                         "expected": float(fav[m].mean())})
    return pd.DataFrame(rows)


def block_bootstrap_diff(df: pd.DataFrame, a: str, b: str, metric="log_loss", n_boot=2000, seed=11) -> dict:
    """CI for mean(metric_a − metric_b), resampling whole season-weeks (games in a week are correlated)."""
    rng = np.random.default_rng(seed)
    f = log_loss_vec if metric == "log_loss" else (lambda y, p: (np.asarray(p) - np.asarray(y)) ** 2)
    d = pd.DataFrame({"blk": df.season.astype(str) + "-" + df.week.astype(str),
                      "diff": f(df.y, df[a]) - f(df.y, df[b])})
    g = d.groupby("blk")["diff"].agg(["sum", "count"])
    s, c = g["sum"].values, g["count"].values
    k = len(g)
    boots = np.empty(n_boot)
    for i in range(n_boot):
        j = rng.integers(0, k, k)
        boots[i] = s[j].sum() / c[j].sum()
    return {"mean_diff": float(s.sum() / c.sum()), "ci_lo": float(np.percentile(boots, 2.5)),
            "ci_hi": float(np.percentile(boots, 97.5)), "p_a_better": float((boots < 0).mean())}

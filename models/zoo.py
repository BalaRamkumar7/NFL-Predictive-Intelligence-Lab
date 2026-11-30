"""Model definitions. Every model exposes fit(train_df, val_df|None) and predict(df) -> P(home win).

Preprocessing (imputation, scaling) and calibration are fit inside fit() on training/validation
rows only, so nothing about the test season leaks in.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)

GROUPS: dict[str, list[str]] = {
    "elo": ["elo_diff"],
    "efficiency": ["d_off_epa", "d_def_epa", "d_off_pass_epa", "d_def_pass_epa", "d_off_sr", "d_def_sr",
                   "d_m_pass", "d_m_rush"],
    "results": ["d_pt_diff", "d_season_wpct"],
    "form": ["d_off_epa_form", "d_def_epa_form", "d_pt_diff_form"],
    "qb": ["d_qb_rating", "d_qb_vs_team", "d_qb_change"],
    "st_turnovers": ["d_st_epa", "d_off_to_rate", "d_def_to_rate", "d_off_sack_rate", "d_def_sack_rate"],
    "situational": ["home", "rest_diff", "home_bye", "away_bye", "home_short", "away_short", "travel_k",
                    "tz_shift", "div_game", "dome", "postseason"],
    "injuries": ["d_inj_off", "d_inj_def"],
    "market": ["mkt_logit"],
    "weather_oracle": ["cold", "windy"],
}
CORE = ["elo", "efficiency", "results", "form", "qb", "st_turnovers", "situational"]


def cols(groups: list[str]) -> list[str]:
    return [c for g in groups for c in GROUPS[g]]


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["travel_k"] = df.travel_miles / 1000.0
    df["cold"] = ((df.temp < 35) & (df.dome == 0)).astype(float)
    df["windy"] = ((df.wind >= 15) & (df.dome == 0)).astype(float)
    return df


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class HomeRate:
    name, label, family = "home_rate", "Home-field only", "baseline"

    def fit(self, tr, va=None):
        self.p = tr.loc[tr.home == 1, "y"].mean()
        return self

    def predict(self, df):
        return np.where(df.home == 1, self.p, 0.5)


class LR:
    """Regularised logistic regression; C tuned on the validation season when given."""
    family = "logistic"

    def __init__(self, groups, name, label, grid=(0.003, 0.01, 0.03, 0.1, 0.3, 1.0)):
        self.groups, self.name, self.label, self.grid = groups, name, label, grid
        self.features = cols(groups)

    def _make(self, C):
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(C=C, max_iter=2000))

    def fit(self, tr, va=None):
        """Choose C, then fit.

        * several candidate C values and a validation season -> pick C by validation log loss
        * exactly one C value -> use it (fix 2026-10-23: this used to be silently replaced by 0.1)
        * several values and no validation season -> error, rather than guess
        Whenever a validation season is given, the final model is refit on train + validation, so a
        fixed-C fit (ablations, bootstrap) follows the same path as the tuned model it is compared to.
        """
        has_va = va is not None and len(va) > 0
        if len(self.grid) == 1:
            C = float(self.grid[0])
        elif has_va:
            scores = {c: log_loss(va.y, self._make(c).fit(tr[self.features], tr.y).predict_proba(va[self.features])[:, 1])
                      for c in self.grid}
            C = min(scores, key=scores.get)
        else:
            raise ValueError(f"{self.name}: choose C from a validation season or pass a single-value grid")
        if has_va:
            tr = pd.concat([tr, va])          # refit on train+val with the chosen C
        self.C = C
        self.model = self._make(C).fit(tr[self.features], tr.y)
        return self

    def predict(self, df):
        return self.model.predict_proba(df[self.features])[:, 1]

    def contributions(self, df) -> pd.DataFrame:
        """Per-feature logit contributions relative to the training mean (x−μ)/σ·β."""
        imp, sc, lr = self.model.steps[0][1], self.model.steps[1][1], self.model.steps[2][1]
        z = sc.transform(imp.transform(df[self.features]))
        return pd.DataFrame(z * lr.coef_[0], columns=self.features, index=df.index)


class EloRaw:
    name, label, family = "elo", "Elo (538-style)", "rating"

    def fit(self, tr, va=None):
        return self

    def predict(self, df):
        return df.p_home_elo.values


class Market:
    name, label, family = "market", "Market (de-vigged moneyline)", "benchmark"

    def fit(self, tr, va=None):
        return self

    def predict(self, df):
        return df.p_home_mkt.values


class GBM:
    """LightGBM, shallow + strongly regularised; hyperparameters picked on the validation season,
    then Platt-calibrated on that season's out-of-sample predictions."""
    name, label, family = "gbm", "Gradient boosting (LightGBM)", "tree"

    GRID = [dict(num_leaves=4, n_estimators=200, learning_rate=0.03, min_child_samples=80),
            dict(num_leaves=8, n_estimators=150, learning_rate=0.03, min_child_samples=80),
            dict(num_leaves=4, n_estimators=400, learning_rate=0.02, min_child_samples=120),
            dict(num_leaves=16, n_estimators=100, learning_rate=0.03, min_child_samples=150)]

    def __init__(self, groups=CORE):
        self.features = cols(groups)

    def _make(self, params):
        import lightgbm as lgb
        return lgb.LGBMClassifier(subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0,
                                  random_state=7, verbose=-1, **params)

    def fit(self, tr, va=None):
        best, self.params = np.inf, self.GRID[0]
        self.cal = None
        if va is not None and len(va):
            for prm in self.GRID:
                m = self._make(prm).fit(tr[self.features], tr.y)
                pv = m.predict_proba(va[self.features])[:, 1]
                s = log_loss(va.y, pv)
                if s < best:
                    best, self.params, pv_best = s, prm, pv
            self.cal = LogisticRegression(C=1e6).fit(logit(pv_best).reshape(-1, 1), va.y)
        self.model = self._make(self.params).fit(tr[self.features], tr.y)
        return self

    def predict(self, df):
        p = self.model.predict_proba(df[self.features])[:, 1]
        if self.cal is not None:
            p = self.cal.predict_proba(logit(p).reshape(-1, 1))[:, 1]
        return p


class Stack:
    """Logistic stacking of member logits. Fit ONLY on earlier seasons' out-of-sample predictions."""
    family = "ensemble"

    def __init__(self, members: list[str], name: str, label: str, C: float = 1.0):
        self.members, self.name, self.label, self.C = members, name, label, C

    def fit_oos(self, oos: pd.DataFrame):
        X = np.column_stack([logit(oos[m]) for m in self.members])
        self.model = LogisticRegression(C=self.C).fit(X, oos.y)
        return self

    def predict_from(self, preds: pd.DataFrame):
        X = np.column_stack([logit(preds[m]) for m in self.members])
        return self.model.predict_proba(X)[:, 1]

    def weights(self) -> dict[str, float]:
        return dict(zip(self.members, self.model.coef_[0].round(3).tolist()))


def base_models(include_injuries: bool = False) -> list:
    m = [HomeRate(),
         LR(["results", "situational"], "record_pd", "Record + point differential + situational"),
         LR(["elo", "situational"], "elo_lr", "Elo + situational (logistic)"),
         EloRaw(),
         LR(CORE, "lr", "Logistic regression (all core features)"),
         GBM(CORE),
         Market()]
    if include_injuries:
        m.append(LR(CORE + ["injuries"], "lr_inj", "Logistic regression + injury report"))
    return m

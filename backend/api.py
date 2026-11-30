"""Read-only prediction API over the pipeline's outputs.

    uvicorn backend.api:app --port 8000
"""
from __future__ import annotations

import json

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from pipelines.ingest import ROOT

app = FastAPI(title="NFL Predictive Intelligence Lab", version="0.1")
ARCHIVE = ROOT / "data" / "archive" / "predictions.parquet"


class Prediction(BaseModel):
    game_id: str
    week: int
    kickoff_utc: str
    home_team: str
    away_team: str
    status: str
    model_version: str
    prediction_ts: str
    revision: int
    p_home: float = Field(ge=0, le=1)
    p_away: float = Field(ge=0, le=1)
    p_lo: float
    p_hi: float
    confidence: str
    predicted_winner: str
    p_market: float | None
    feature_snapshot_id: str
    factors: list[dict]
    scenarios: list[dict]
    flags: list[str]


def _rows(df: pd.DataFrame) -> list[Prediction]:
    out = []
    for r in df.to_dict("records"):
        r["factors"], r["scenarios"], r["flags"] = (json.loads(r["factors_json"]), json.loads(r["scenarios_json"]),
                                                    json.loads(r["flags_json"]))
        r["p_market"] = None if pd.isna(r["p_market"]) else r["p_market"]
        out.append(Prediction(**{k: r[k] for k in Prediction.model_fields}))
    return out


def _latest() -> pd.DataFrame:
    a = pd.read_parquet(ARCHIVE)
    return a.sort_values("revision").groupby("game_id").tail(1).sort_values("kickoff_utc")


@app.get("/health")
def health():
    return json.loads((ROOT / "reports" / "data_quality.json").read_text())["totals"]


@app.get("/predictions", response_model=list[Prediction])
def predictions(week: int | None = None):
    d = _latest()
    return _rows(d[d.week == week] if week is not None else d)


@app.get("/predictions/{game_id}/history", response_model=list[Prediction])
def history(game_id: str):
    a = pd.read_parquet(ARCHIVE)
    d = a[a.game_id == game_id].sort_values("revision")
    if d.empty:
        raise HTTPException(404, f"no predictions for {game_id}")
    return _rows(d)


@app.get("/models/leaderboard")
def leaderboard():
    r = json.loads((ROOT / "reports" / "backtest_latest.json").read_text())
    return {"window": r["window"], "selection": r["selection"], "leaderboard": r["leaderboard"]}

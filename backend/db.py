"""DuckDB catalogue over the Parquet store: `python -m backend.db` (re)creates data/lab.duckdb views.

    duckdb data/lab.duckdb "select week, home_team, p_home from predictions order by kickoff_utc"
"""
from __future__ import annotations

import duckdb

from pipelines.ingest import ROOT

VIEWS = {
    "games": "data/clean/games.parquet",
    "team_game": "data/clean/team_game.parquet",
    "qb_game": "data/clean/qb_game.parquet",
    "injuries": "data/clean/injuries.parquet",
    "game_features": "data/features/game_features.parquet",
    "team_week": "data/features/team_week.parquet",
    "predictions": "data/archive/predictions.parquet",
    "backtest": "data/archive/backtest/latest.parquet",
}


def connect(read_only: bool = False) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(str(ROOT / "data" / "lab.duckdb"), read_only=read_only)
    return con


def build() -> list[str]:
    con = connect()
    made = []
    for name, rel in VIEWS.items():
        p = ROOT / rel
        if p.exists():
            con.execute(f"create or replace view {name} as select * from read_parquet('{p.as_posix()}')")
            made.append(name)
    con.close()
    return made


if __name__ == "__main__":
    print(build())

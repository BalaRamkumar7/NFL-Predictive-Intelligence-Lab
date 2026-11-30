"""Team identity: franchise mapping (relocations), home-stadium coordinates, time zones, display data.

Coordinates are approximate home-stadium locations; old codes (OAK, SD, STL) keep the
pre-relocation city so historical travel distances are correct.
"""
from __future__ import annotations

import math

# raw nflverse code -> stable franchise id (current code)
FRANCHISE = {"OAK": "LV", "SD": "LAC", "STL": "LA"}

# code -> (lat, lon, utc_offset_standard_hours, name, primary color)
TEAMS: dict[str, tuple[float, float, int, str, str]] = {
    "ARI": (33.528, -112.263, -7, "Arizona Cardinals", "#97233F"),
    "ATL": (33.755, -84.401, -5, "Atlanta Falcons", "#A71930"),
    "BAL": (39.278, -76.623, -5, "Baltimore Ravens", "#6B4FBB"),
    "BUF": (42.774, -78.787, -5, "Buffalo Bills", "#00338D"),
    "CAR": (35.226, -80.853, -5, "Carolina Panthers", "#0085CA"),
    "CHI": (41.862, -87.617, -6, "Chicago Bears", "#C83803"),
    "CIN": (39.095, -84.516, -5, "Cincinnati Bengals", "#FB4F14"),
    "CLE": (41.506, -81.700, -5, "Cleveland Browns", "#FF3C00"),
    "DAL": (32.748, -97.093, -6, "Dallas Cowboys", "#869397"),
    "DEN": (39.744, -105.020, -7, "Denver Broncos", "#FB4F14"),
    "DET": (42.340, -83.046, -5, "Detroit Lions", "#0076B6"),
    "GB": (44.501, -88.062, -6, "Green Bay Packers", "#FFB612"),
    "HOU": (29.685, -95.411, -6, "Houston Texans", "#A71930"),
    "IND": (39.760, -86.164, -5, "Indianapolis Colts", "#2F6FD6"),
    "JAX": (30.324, -81.637, -5, "Jacksonville Jaguars", "#006778"),
    "KC": (39.049, -94.484, -6, "Kansas City Chiefs", "#E31837"),
    "LA": (33.953, -118.339, -8, "Los Angeles Rams", "#2F6FD6"),
    "LAC": (33.953, -118.339, -8, "Los Angeles Chargers", "#0080C6"),
    "LV": (36.091, -115.184, -8, "Las Vegas Raiders", "#A5ACAF"),
    "MIA": (25.958, -80.239, -5, "Miami Dolphins", "#008E97"),
    "MIN": (44.974, -93.258, -6, "Minnesota Vikings", "#7C4DBF"),
    "NE": (42.091, -71.264, -5, "New England Patriots", "#C60C30"),
    "NO": (29.951, -90.081, -6, "New Orleans Saints", "#D3BC8D"),
    "NYG": (40.814, -74.074, -5, "New York Giants", "#2F5FD0"),
    "NYJ": (40.814, -74.074, -5, "New York Jets", "#2E8B57"),
    "PHI": (39.901, -75.168, -5, "Philadelphia Eagles", "#1E8A8F"),
    "PIT": (40.447, -80.016, -5, "Pittsburgh Steelers", "#FFB612"),
    "SEA": (47.595, -122.332, -8, "Seattle Seahawks", "#69BE28"),
    "SF": (37.403, -121.970, -8, "San Francisco 49ers", "#C9243F"),
    "TB": (27.976, -82.503, -5, "Tampa Bay Buccaneers", "#D50A0A"),
    "TEN": (36.166, -86.771, -6, "Tennessee Titans", "#4B92DB"),
    "WAS": (38.908, -76.864, -5, "Washington Commanders", "#B3313A"),
    # pre-relocation codes
    "OAK": (37.751, -122.201, -8, "Oakland Raiders", "#A5ACAF"),
    "SD": (32.783, -117.120, -8, "San Diego Chargers", "#0080C6"),
    "STL": (38.633, -90.188, -6, "St. Louis Rams", "#2F6FD6"),
}

DOME_TEAMS_2026 = {"ARI", "ATL", "DAL", "DET", "HOU", "IND", "LA", "LAC", "LV", "MIN", "NO"}


def franchise(code: str) -> str:
    return FRANCHISE.get(code, code)


def haversine_miles(a: str, b: str) -> float:
    la1, lo1, *_ = TEAMS[a]
    la2, lo2, *_ = TEAMS[b]
    p1, p2 = math.radians(la1), math.radians(la2)
    dp, dl = p2 - p1, math.radians(lo2 - lo1)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 3958.8 * 2 * math.asin(math.sqrt(h))


TZ = {**{t: "America/New_York" for t in ["ATL", "BAL", "BUF", "CAR", "CIN", "CLE", "DET", "JAX", "MIA", "NE", "NYG",
                                           "NYJ", "PHI", "PIT", "TB", "WAS"]},
      "IND": "America/Indiana/Indianapolis", "DEN": "America/Denver", "ARI": "America/Phoenix",
      **{t: "America/Chicago" for t in ["CHI", "DAL", "GB", "HOU", "KC", "MIN", "NO", "TEN", "STL"]},
      **{t: "America/Los_Angeles" for t in ["LA", "LAC", "LV", "SEA", "SF", "OAK", "SD"]}}


def tz_shift(away: str, home: str, when=None) -> float:
    """Hours the away team's body clock is shifted at kickoff (positive = travelling east).

    Audit fix: uses real UTC offsets on the game date (Arizona does not observe DST, so
    ARI↔Pacific games are a 0-hour shift for most of the season, not 1)."""
    if when is None:
        return TEAMS[home][2] - TEAMS[away][2]
    from zoneinfo import ZoneInfo
    off = lambda t: when.astimezone(ZoneInfo(TZ[t])).utcoffset().total_seconds() / 3600
    return off(home) - off(away)

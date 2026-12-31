"""AutoScout tables cover one competition-season, with IDs scoped to a provider.

Each positive-minute appearance has a unique player-match key. Dates are ISO
strings. Counts include zeros and exclude own goals from goals and attempts.
Unknown xG stays null, including in aggregates. Unmatched shots invalidate
the team's total without discarding known individual xG.
"""

import polars as pl

TEAM_MATCH_KEY = ["match_id", "team_id"]
PLAYER_MATCH_KEY = [*TEAM_MATCH_KEY, "player_id"]
PLAYER_SEASON_KEY = ["team_id", "player_id"]

ADDITIVE_STATS = (
    "minutes",
    "goals",
    "assists",
    "shots",
    "key_passes",
    "passes",
    "passes_completed",
    "tackles_won",
    "interceptions",
    "ball_recoveries",
    "touches",
    "touches_att_pen_area",
    "aerials_won",
    "fouled",
    "dispossessed",
    "clearances",
    "crosses",
)
_COUNTS = dict.fromkeys(ADDITIVE_STATS, pl.Float64)

PLAYER_MATCHES = pl.Schema(
    {
        **dict.fromkeys(PLAYER_MATCH_KEY, pl.String),
        "position": pl.String,
        "date": pl.String,
        "team": pl.String,
        "player": pl.String,
        **_COUNTS,
        "xg": pl.Float64,
        "npxg": pl.Float64,
        "unmatched_team_shots": pl.Boolean,
    }
)

PLAYERS = pl.Schema(
    {
        **dict.fromkeys(PLAYER_SEASON_KEY, pl.String),
        **_COUNTS,
        "player": pl.String,
        "team": pl.String,
        "games": pl.UInt32,
        "xg": pl.Float64,
        "npxg": pl.Float64,
        "position": pl.String,
        "passes_pct": pl.Float64,
    }
)

TEAM_MATCHES = pl.Schema(
    {
        **dict.fromkeys(TEAM_MATCH_KEY, pl.String),
        "date": pl.String,
        "team": pl.String,
        "passes": pl.Float64,
        "xg_for": pl.Float64,
        "opponent": pl.String,
        "xg_against": pl.Float64,
        "pass_share_pct": pl.Float64,
    }
)

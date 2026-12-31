"""AutoScout tables cover one competition-season, with IDs scoped to a provider.

Each positive-minute appearance has a unique player-match key. Dates are ISO
strings. Counts include zeros and exclude own goals from goals and attempts.
Unknown xG stays null, including in aggregates. Unmatched shots invalidate
the team's total without discarding known individual xG.
"""

import polars as pl

from autoscout.stats import PLAYER_STATS

SCHEMA_VERSION = 2

TEAM_MATCH_KEY = ["match_id", "team_id"]
PLAYER_MATCH_KEY = [*TEAM_MATCH_KEY, "player_id"]
PLAYER_SEASON_KEY = ["team_id", "player_id"]

CORE_STATS = (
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
# Preserve schema 2 order. These four columns are computed separately.
EXTRA_STATS = tuple(
    sorted(
        PLAYER_STATS.keys() - set(CORE_STATS) - {"games", "passes_pct", "xg", "npxg"}
    )
)
ADDITIVE_STATS = CORE_STATS + EXTRA_STATS
APPEARANCE_DETAILS = (
    "position_side",
    "formation_place",
    "sub_position",
    "first_name",
    "last_name",
    "short_first_name",
)
_COUNTS = dict.fromkeys(ADDITIVE_STATS, pl.Float64)

PLAYER_MATCHES = pl.Schema(
    {
        **dict.fromkeys(PLAYER_MATCH_KEY, pl.String),
        "position": pl.String,
        **dict.fromkeys(APPEARANCE_DETAILS, pl.String),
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

# One row per event. IDs are opaque and scoped to the provider. Event dates
# are typed for Parquet, unlike the ISO dates in the appearance CSVs.
EVENT_KEY = ["match_id", "event_id"]
EVENTS = pl.Schema(
    {
        "competition": pl.String,
        "season": pl.Int32,
        "date": pl.Date,
        "match_id": pl.String,
        "event_id": pl.String,
        "event_index": pl.UInt32,
        "period": pl.Int16,
        "minute": pl.Int16,
        "second": pl.Int16,
        "team_id": pl.String,
        "player_id": pl.String,
        "player_name": pl.String,
        "event_type": pl.String,
        "outcome": pl.Boolean,
        "x": pl.Float64,
        "y": pl.Float64,
        "end_x": pl.Float64,
        "end_y": pl.Float64,
        "is_cross": pl.Boolean,
        "is_through_ball": pl.Boolean,
        "is_throw_in": pl.Boolean,
        "is_goal_kick": pl.Boolean,
        "body_part": pl.String,
        "situation": pl.String,
        "big_chance": pl.Boolean,
        "is_goal": pl.Boolean,
        "is_own_goal": pl.Boolean,
        "is_blocked": pl.Boolean,
        "provider_xg": pl.Float64,
        "provider_xgot": pl.Float64,
        "goalmouth_y": pl.Float64,
        "goalmouth_z": pl.Float64,
        # Nullable provider metadata. Generic consumers must not interpret it.
        "type_id": pl.Int32,
        "qualifier_json": pl.String,
    }
)

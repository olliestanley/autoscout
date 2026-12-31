"""Translate Opta codes while retaining provider IDs and raw qualifiers."""

import polars as pl

EVENT_TYPES = {
    1: "pass",
    2: "offside_pass",
    3: "take_on",
    4: "foul",
    5: "out",
    6: "corner_awarded",
    7: "tackle",
    8: "interception",
    9: "turnover",
    10: "save",
    11: "claim",
    12: "clearance",
    13: "shot",
    14: "shot",
    15: "shot",
    16: "shot",
    17: "card",
    18: "player_off",
    19: "player_on",
    20: "player_retired",
    22: "player_becomes_goalkeeper",
    24: "condition_change",
    25: "official_change",
    27: "delay_start",
    28: "delay_end",
    30: "period_end",
    32: "period_start",
    34: "team_setup",
    37: "collection_end",
    40: "formation_change",
    41: "punch",
    42: "skill",
    43: "deleted",
    44: "aerial",
    45: "challenge",
    49: "ball_recovery",
    50: "dispossessed",
    51: "error",
    52: "keeper_pickup",
    53: "cross_not_claimed",
    54: "smother",
    55: "offside_provoked",
    56: "shield",
    57: "foul_throw",
    58: "penalty_faced",
    59: "keeper_sweeper",
    60: "chance_missed",
    61: "ball_touch",
    65: "referee_decision",
    67: "fifty_fifty",
    68: "referee_drop_ball",
    70: "injury_time",
    71: "coach_setup",
    74: "blocked_pass",
    75: "delayed_start",
    79: "coverage_interruption",
    80: "drop_ball",
    81: "obstacle",
    83: "attempted_tackle",
    84: "deleted_after_review",
}

PASS_FLAGS = {
    "is_cross": 2,
    "is_through_ball": 4,
    "is_throw_in": 107,
    "is_goal_kick": 124,
}


def _has(code: int) -> pl.Expr:
    # Flag qualifiers are present with a JSON null value, so check key presence.
    return pl.col("qualifier_json").str.contains(rf'"{code}"\s*:')


def normalize(raw: pl.DataFrame) -> pl.DataFrame:
    """Preserve every event, including administrative and unrecognised types."""
    is_pass = pl.col("type_id").is_in([1, 2])
    return raw.rename({"period_id": "period"}).with_columns(
        pl.col("event_id").cast(pl.Int64),
        pl.col("period", "minute", "second", "type_id").cast(pl.Int16),
        pl.col("player_id", "team_id", "player_name").replace("", None),
        pl.col("outcome").cast(pl.Boolean),
        event_type=pl.col("type_id").replace_strict(EVENT_TYPES, default="unknown"),
        # The upstream scraper writes zero for absent coordinates. A qualified
        # zero, e.g. a ball ending on the touchline, is a real coordinate.
        end_x=pl.when(_has(140)).then(pl.col("end_x")),
        end_y=pl.when(_has(141)).then(pl.col("end_y")),
        **{
            name: pl.when(is_pass).then(_has(code)) for name, code in PASS_FLAGS.items()
        },
    )


def with_link_context(stream: pl.DataFrame) -> pl.DataFrame:
    """Annotate canonical Opta events for position and action inference.

    Qualifier 145 identifies a substitute's incoming slot. Flags 29 and
    210 indicate an assisted attempt and a setup respectively. Local
    related-event IDs (233) are not canonical event IDs.
    """
    return stream.with_columns(
        incoming_slot=pl.when(pl.col("event_type") == "player_on").then(
            pl.col("qualifier_json").str.json_path_match("$.145")
        ),
        is_restart=pl.col("qualifier_json").str.contains(r'"(?:5|6|107|124|127)"\s*:'),
        is_assisted=_has(29),
        is_setup=_has(210),
        has_opponent_link=_has(233),
    )

"""Six broad scouting groups from appearance roles and optional formation slots."""

import polars as pl

from .schema import PLAYER_MATCH_KEY, PLAYER_SEASON_KEY, TEAM_MATCH_KEY


def position_group(position: str = "position", side: str = "position_side") -> pl.Expr:
    """Map starting positions to GK/CB/FB/CM/FW/ST. Ambiguous roles stay null."""
    role = pl.col(position)
    wide = pl.col(side).is_in(["Left", "Right"])
    central = pl.col(side).str.contains("Centre")
    return (
        pl.when(role == "Goalkeeper")
        .then(pl.lit("GK"))
        .when((role == "Defender") & central)
        .then(pl.lit("CB"))
        .when((role == "Wing Back") | ((role == "Defender") & wide))
        .then(pl.lit("FB"))
        .when(role == "Striker")
        .then(pl.lit("ST"))
        .when((role == "Attacking Midfielder") | ((role == "Midfielder") & wide))
        .then(pl.lit("FW"))
        .when(role.is_in(["Midfielder", "Defensive Midfielder"]))
        .then(pl.lit("CM"))
        .alias("position_group")
    )


def season_positions(
    matches: pl.DataFrame, stream: pl.DataFrame | None = None, *, by_team: bool = True
) -> pl.DataFrame:
    """Classify each player by most starting minutes, breaking ties alphabetically.

    For players without classified starts, estimate from substitute keeper
    metadata or player_on events with an incoming_slot string (see
    opta.with_link_context). Slots refer to the initial formation and may
    change meaning during play. Unknown roles remain null.
    """
    keys = PLAYER_SEASON_KEY if by_team else ["player_id"]
    rows = matches.filter(pl.col("minutes") > 0).select(
        *PLAYER_MATCH_KEY,
        "position",
        "formation_place",
        "sub_position",
        "minutes",
        position_group(),
    )
    if stream is not None and "incoming_slot" in stream.columns:
        slots = (
            rows.filter(
                pl.col("position_group").is_not_null()
                & (pl.col("formation_place") != "")
            )
            .group_by(*TEAM_MATCH_KEY, "formation_place")
            .agg(
                pl.when(pl.col("position_group").n_unique() == 1)
                .then(pl.col("position_group").first())
                .alias("slot_role")
            )
        )
        incoming = (
            stream.filter(pl.col("event_type") == "player_on")
            .select(*PLAYER_MATCH_KEY, pl.col("incoming_slot").alias("formation_place"))
            .join(slots, on=[*TEAM_MATCH_KEY, "formation_place"], how="left")
        )
        rows = rows.join(
            incoming.drop("formation_place"),
            on=PLAYER_MATCH_KEY,
            how="left",
            validate="1:1",
        )
    else:
        rows = rows.with_columns(slot_role=pl.lit(None, dtype=pl.String))

    substitute = pl.col("position") == "Substitute"
    candidates = rows.with_columns(
        estimated=substitute,
        position_group=pl.when(substitute)
        .then(
            pl.when(pl.col("sub_position") == "Goalkeeper")
            .then(pl.lit("GK"))
            .otherwise(pl.col("slot_role"))
        )
        .otherwise(pl.col("position_group")),
    ).drop_nulls("position_group")
    best = (
        candidates.group_by(*keys, "estimated", "position_group")
        .agg(pl.col("minutes").sum())
        .sort(
            ["estimated", "minutes", "position_group"], descending=[False, True, False]
        )
        .unique(keys, keep="first")
        .select(*keys, "position_group", "estimated")
    )
    return rows.select(keys).unique().join(best, on=keys, how="left").sort(keys)

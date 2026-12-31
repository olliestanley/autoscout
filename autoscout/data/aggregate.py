"""Aggregate canonical player appearances within a competition-season."""

import polars as pl

from autoscout.stats import EVENT_STATS

from .schema import ADDITIVE_STATS, PLAYER_MATCH_KEY, PLAYER_SEASON_KEY, TEAM_MATCH_KEY


def season_players(
    matches: pl.DataFrame, *, event_stats: pl.DataFrame | None = None
) -> pl.DataFrame:
    """One row per player and club, optionally with additive event totals.

    Pass the output of events.player_stats or a subset with PLAYER_MATCH_KEY.
    A missing appearance or null metric invalidates its season total.
    """
    extra = []
    if event_stats is not None:
        extra = [name for name in EVENT_STATS if name in event_stats.columns]
        if not extra:
            raise ValueError("Expected registered event statistics")
        matches = matches.join(
            event_stats.select(*PLAYER_MATCH_KEY, *extra),
            on=PLAYER_MATCH_KEY,
            how="left",
            validate="1:1",
            maintain_order="left",
        )
    stats = pl.col([*ADDITIVE_STATS, *extra])
    keys = PLAYER_SEASON_KEY
    results = matches.group_by(keys).agg(
        pl.when(stats.count() == pl.len()).then(stats.sum()),
        pl.col("player", "team").drop_nulls().last(),
        games=pl.len(),
        **{
            col: pl.when(pl.col(col).count() == pl.len()).then(pl.col(col).sum())
            for col in ("xg", "npxg")
        },
    )
    roles = (
        matches.filter(~pl.col("position").is_in(["Substitute", ""]))
        .group_by(*keys, "position")
        .agg(pl.col("minutes").sum())
        .sort("minutes", "position")
        .unique(subset=keys, keep="last")
        .select(*keys, "position")
    )
    return (
        results.join(roles, on=keys, how="left")
        .with_columns(
            passes_pct=pl.when(pl.col("passes") > 0).then(
                100 * pl.col("passes_completed") / pl.col("passes")
            )
        )
        .sort(keys)
    )


def team_matches(matches: pl.DataFrame) -> pl.DataFrame:
    """Return both perspectives of each match, including attempted-pass share."""
    teams = matches.group_by(TEAM_MATCH_KEY).agg(
        pl.col("date", "team").drop_nulls().first(),
        pl.col("passes").sum(),
        xg_for=pl.when(
            (pl.col("xg").count() == pl.len()) & ~pl.col("unmatched_team_shots").any()
        ).then(pl.col("xg").sum()),
    )
    if teams.group_by("match_id").len().filter(pl.col("len") != 2).height:
        raise ValueError("Expected two teams per match")
    passes = pl.col("passes")
    return teams.with_columns(
        opponent=pl.col("team").reverse().over("match_id"),
        xg_against=pl.col("xg_for").reverse().over("match_id"),
        pass_share_pct=pl.when(
            (passes.is_finite() & (passes > 0)).all().over("match_id")
        ).then(100 * passes / passes.sum().over("match_id")),
    ).sort("date", "match_id", "team_id")

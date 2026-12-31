"""Provider-independent access to one competition-season of events."""

from pathlib import Path
from typing import Protocol

import polars as pl

from autoscout.data import pannadata
from autoscout.data.schema import EVENTS, TEAM_MATCH_KEY


class EventProvider(Protocol):
    def load_events(
        self, cache: Path, competition: str, season: int
    ) -> pl.DataFrame: ...


def load(
    competition: str,
    season: int,
    *,
    cache: Path = Path("data/pannadata/cache"),
    provider: EventProvider = pannadata,
) -> pl.DataFrame:
    """Read canonical events from a provider's cache, in match order."""
    stream = provider.load_events(cache, competition, season)
    if stream.schema != EVENTS:
        raise ValueError("Provider must return the AutoScout EVENTS schema")
    return stream


def audit(stream: pl.DataFrame, appearances: pl.DataFrame) -> pl.DataFrame:
    """Compare each team-match with player appearances, retaining missing sides."""
    keys = TEAM_MATCH_KEY
    attempts = (pl.col("event_type") == "shot") & ~pl.col("is_own_goal").fill_null(
        False
    )
    observed = (
        stream.filter(pl.col("team_id").is_not_null())
        .group_by(keys)
        .agg(
            events=pl.len(),
            event_shots=attempts.sum(),
            event_goals=(attempts & pl.col("is_goal")).sum(),
            unenriched_shots=(attempts & pl.col("is_goal").is_null()).sum(),
        )
    )
    expected = appearances.group_by(keys).agg(
        reported_shots=pl.col("shots").sum(),
        reported_goals=pl.col("goals").sum(),
    )
    return (
        observed.join(expected, on=keys, how="full", coalesce=True)
        .with_columns(
            consistent=(
                (pl.col("event_shots") == pl.col("reported_shots"))
                & (pl.col("event_goals") == pl.col("reported_goals"))
                & (pl.col("unenriched_shots") == 0)
            ).fill_null(False)
        )
        .sort(keys)
    )

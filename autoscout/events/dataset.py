"""Build one competition-season of events without applying model eligibility rules."""

import warnings
from pathlib import Path

import polars as pl

from autoscout.data import pannadata
from autoscout.events.opta import normalize

KEY = ["match_id", "event_id"]
SHOT_FIELDS = [
    "body_part",
    "situation",
    "big_chance",
    "is_goal",
    "is_own_goal",
    "is_blocked",
    "xg",
    "xgot",
    "goalmouth_y",
    "goalmouth_z",
]


def _enrich(stream: pl.DataFrame, shots: pl.DataFrame) -> pl.DataFrame:
    # Use the full feed's locations and order. The shot file can contain
    # corrections that have no event in the full feed.
    attempts = stream.filter(pl.col("event_type") == "shot").select(
        *KEY, "team_id", "player_id", "type_id"
    )
    details = shots.with_columns(
        pl.col("player_id", "team_id").replace("", None)
    ).rename({"xg": "provider_xg", "xgot": "provider_xgot"})
    paired = attempts.join(details, on=KEY, how="inner", validate="1:1")
    if paired.filter(
        pl.any_horizontal(
            pl.col(name).ne_missing(pl.col(f"{name}_right"))
            for name in ("team_id", "player_id", "type_id")
        )
    ).height:
        raise ValueError("Conflicting shot identities in Pannadata feeds")
    if paired.height != shots.height or paired.height != attempts.height:
        warnings.warn(
            f"Unmatched shots: {shots.height - paired.height} only in shot file, "
            f"{attempts.height - paired.height} only in event stream",
            stacklevel=2,
        )
    enriched = paired.select(
        *KEY, *[c for c in details.columns if c not in attempts.columns]
    )
    return stream.join(
        enriched, on=KEY, how="left", validate="1:1", maintain_order="left"
    )


def load(
    competition: str, season: int, *, cache: Path = Path("data/pannadata/cache")
) -> pl.DataFrame:
    """Load cached events in match order. Season is the ending year."""
    league = pannadata.LEAGUES[competition]
    label = f"{season - 1}-{season}"
    raw = pannadata.read_season(
        cache / pannadata.event_asset(competition),
        league,
        label,
        [
            *KEY,
            "type_id",
            "team_id",
            "player_id",
            "player_name",
            "period_id",
            "minute",
            "second",
            "x",
            "y",
            "end_x",
            "end_y",
            "outcome",
            "qualifier_json",
        ],
    )
    if raw.is_empty():
        raise ValueError(f"No events for {league} {label}")
    stream = normalize(raw)
    if stream.select(pl.any_horizontal(pl.col(KEY).is_null()).any()).item():
        raise ValueError("Missing match or event ID")

    stats, shot_file = pannadata.ASSETS
    dates = (
        pannadata.read_season(cache / stats, league, label, ["match_id", "match_date"])
        .select(
            "match_id",
            date=pl.col("match_date").cast(pl.String).str.slice(0, 10).str.to_date(),
        )
        .unique()
    )
    shots = pannadata.read_season(
        cache / shot_file,
        league,
        label,
        [*KEY, "team_id", "player_id", "type_id", *SHOT_FIELDS],
    )
    stream = _enrich(stream, shots).join(
        dates, on="match_id", how="left", validate="m:1", maintain_order="left"
    )
    if stream["date"].null_count():
        warnings.warn("Events missing match dates in player stats", stacklevel=2)
    # Period 16 is pre-match. First-half added time can overlap the
    # second-half clock. Preserve provider row order for same-second ties.
    return (
        stream.with_columns(competition=pl.lit(competition), season=pl.lit(season))
        .sort(
            "date",
            "match_id",
            pl.col("period").replace(16, 0),
            "minute",
            "second",
            maintain_order=True,
        )
        .with_columns(
            event_index=pl.int_range(pl.len(), dtype=pl.UInt32).over("match_id")
        )
    )


def audit(stream: pl.DataFrame, appearances: pl.DataFrame) -> pl.DataFrame:
    """Compare each team-match with player appearances, retaining missing sides."""
    keys = ["match_id", "team_id"]
    attempts = (pl.col("event_type") == "shot") & ~pl.col("is_own_goal").fill_null(
        False
    )
    observed = (
        stream.filter(pl.col("team_id").is_not_null())
        .group_by(keys)
        .agg(
            events=pl.len(),
            event_shots=attempts.sum(),
            event_goals=(attempts & (pl.col("type_id") == 16)).sum(),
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

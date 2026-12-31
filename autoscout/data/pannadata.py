"""Read Pannadata's consolidated Opta release into AutoScout tables."""

import json
import re
import warnings
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import polars as pl

from . import opta
from .schema import (
    APPEARANCE_DETAILS,
    CORE_STATS,
    EVENT_KEY,
    EVENTS,
    EXTRA_STATS,
    PLAYER_MATCH_KEY,
    PLAYER_MATCHES,
    TEAM_MATCH_KEY,
)

RELEASE = "https://api.github.com/repos/peteowen1/pannadata/releases/tags/opta-latest"
ASSETS = ("opta_player_stats.parquet", "opta_shot_events.parquet")
LEAGUES = {
    "eng1": "EPL",
    "spa1": "La_Liga",
    "ita1": "Serie_A",
    "ger1": "Bundesliga",
    "fra1": "Ligue_1",
}
COUNTS = {
    "mins_played": "minutes",
    "goals": "goals",
    "goal_assist": "assists",
    "total_scoring_att": "shots",
    "total_att_assist": "key_passes",
    "total_pass": "passes",
    "accurate_pass": "passes_completed",
    "won_tackle": "tackles_won",
    "interception": "interceptions",
    "ball_recovery": "ball_recoveries",
    "touches": "touches",
    "touches_in_opp_box": "touches_att_pen_area",
    "aerial_won": "aerials_won",
    "was_fouled": "fouled",
    "dispossessed": "dispossessed",
    "total_clearance": "clearances",
    "total_cross": "crosses",
}
# Extended counts are optional in older releases. Map provider spellings
# separately so the stable output schema does not depend on the raw file.
_EXTRA_NAMES = {
    "crosses_completed": "accurate_cross",
    "goal_kicks_completed": "accurate_goal_kicks",
    "keeper_sweeps_completed": "accurate_keeper_sweeper",
    "keeper_throws_completed": "accurate_keeper_throws",
    "launches_completed": "accurate_launches",
    "long_balls_completed": "accurate_long_balls",
    "through_balls_completed": "accurate_through_ball",
    "aerials_lost": "aerial_lost",
    "free_kick_shots": "att_freekick_total",
    "headed_shots": "att_hd_total",
    "penalties_scored": "att_pen_goal",
    "penalties_off_target": "att_pen_miss",
    "penalties_hit_post": "att_pen_post",
    "penalties_saved_by_keeper": "att_pen_target",
    "big_chances_created": "big_chance_created",
    "big_chances_missed": "big_chance_missed",
    "big_chances_scored": "big_chance_scored",
    "passes_blocked": "blocked_pass",
    "challenges_lost": "challenge_lost",
    "clean_sheets": "clean_sheet",
    "corners_taken": "corner_taken",
    "duels_lost": "duel_lost",
    "duels_won": "duel_won",
    "errors_leading_to_goal": "error_lead_to_goal",
    "errors_leading_to_shot": "error_lead_to_shot",
    "starts": "game_started",
    "high_claims_won": "good_high_claim",
    "headed_passes": "head_pass",
    "shots_hit_woodwork": "hit_woodwork",
    "shots_on_target": "ontarget_scoring_att",
    "shots_blocked": "outfielder_block",
    "penalty_goals_conceded": "pen_goals_conceded",
    "penalties_conceded": "penalty_conceded",
    "penalties_faced": "penalty_faced",
    "penalties_saved": "penalty_save",
    "penalties_won": "penalty_won",
    "red_cards": "red_card",
    "saves_inside_box": "saved_ibox",
    "saves_outside_box": "saved_obox",
    "second_yellows": "second_yellow",
    "final_third_passes_completed": "successful_final_third_passes",
    "chipped_passes": "total_chipped_pass",
    "take_ons": "total_contest",
    "final_third_passes": "total_final_third_passes",
    "flick_ons": "total_flick_on",
    "high_claims": "total_high_claim",
    "keeper_sweeps": "total_keeper_sweeper",
    "launches": "total_launches",
    "long_balls": "total_long_balls",
    "offsides": "total_offside",
    "substitutions_off": "total_sub_off",
    "substitute_appearances": "total_sub_on",
    "tackles": "total_tackle",
    "through_balls": "total_through_ball",
    "touches_final_third": "touches_in_final_third",
    "miscontrols": "unsuccessful_touch",
    "take_ons_won": "won_contest",
    "yellow_cards": "yellow_card",
}
EXTRA_COUNTS = {_EXTRA_NAMES.get(stat, stat): stat for stat in EXTRA_STATS}
FIELDS = {"match_date": "date", "team_name": "team", "player_name": "player", **COUNTS}


def event_asset(competition: str) -> str:
    return f"events_{LEAGUES[competition]}.parquet"


def assets_for(events_for: str | None = None) -> tuple[str, ...]:
    return ASSETS if events_for is None else (*ASSETS, event_asset(events_for))


def source_versions(
    cache: Path, *, events_for: str | None = None
) -> dict[Path, str | None]:
    """Return the cached GitHub asset timestamps for just the requested files."""
    stamp = cache / "release.json"
    versions = json.loads(stamp.read_text()) if stamp.exists() else {}
    return {cache / name: versions.get(name) for name in assets_for(events_for)}


def refresh(cache: Path, *, events_for: str | None = None) -> None:
    """Refresh changed assets only. Stage all downloads before replacing files."""
    cache.mkdir(parents=True, exist_ok=True)
    stamp = cache / "release.json"
    previous = json.loads(stamp.read_text()) if stamp.exists() else {}
    with urlopen(RELEASE, timeout=30) as response:
        assets = {a["name"]: a for a in json.load(response)["assets"]}
    requested = assets_for(events_for)
    versions = {name: assets[name]["updated_at"] for name in requested}
    with TemporaryDirectory(dir=cache) as tmp:
        for name in requested:
            asset = assets[name]
            path = cache / name
            if (
                previous.get(name) == versions[name]
                and path.exists()
                and path.stat().st_size == asset["size"]
            ):
                continue
            staged = Path(tmp) / name
            with (
                urlopen(asset["browser_download_url"], timeout=120) as src,
                staged.open("wb") as dest,
            ):
                copyfileobj(src, dest)
            if staged.stat().st_size != asset["size"]:
                raise ValueError(f"Incomplete Pannadata download: {name}")
        for staged in Path(tmp).iterdir():
            staged.replace(cache / staged.name)
        stamp.write_text(json.dumps(previous | versions))


def read_season(
    path: Path,
    competition: str,
    season: str,
    fields: list[str],
    *,
    optional: tuple[str, ...] = (),
) -> pl.DataFrame:
    """Read selected fields from a Pannadata asset using provider league and season labels."""
    table = pl.scan_parquet(path)
    # Raw Opta stats use camelCase, the R dictionary uses snake_case.
    names = {
        re.sub(r"(?<!^)(?=[A-Z])", "_", c).lower(): c
        for c in table.collect_schema().names()
    }
    # Prefer the literal name when both formation_place and formationPlace exist.
    names.update(
        {name: name for name in table.collect_schema().names() if name in names}
    )
    missing = set(["competition", "season", *fields]) - names.keys()
    if missing:
        raise ValueError(f"{path.name} missing columns: {sorted(missing)}")
    return (
        table.filter(
            (pl.col("competition") == competition) & (pl.col("season") == season)
        )
        .select(pl.col(names[c]).alias(c) for c in (*fields, *optional) if c in names)
        .collect()
    )


def player_matches(stats: pl.DataFrame, shots: pl.DataFrame) -> pl.DataFrame:
    """Join scored shots to appearances. Unknown xG stays missing."""
    present = {raw: name for raw, name in EXTRA_COUNTS.items() if raw in stats.columns}
    data = (
        stats.rename(FIELDS | present)
        .filter(pl.col("minutes").fill_nan(None) > 0)
        .with_columns(
            pl.col("date").cast(pl.String).str.slice(0, 10),
            pl.col([*CORE_STATS, *present.values()])
            .cast(pl.Float64)
            .fill_nan(None)
            .fill_null(0),
            *(
                pl.lit(None, dtype=pl.Float64).alias(name)
                for name in EXTRA_STATS
                if name not in present.values()
            ),
            *(
                pl.lit(None, dtype=pl.String).alias(name)
                for name in APPEARANCE_DETAILS
                if name not in stats.columns
            ),
        )
    )
    if data.is_empty():
        raise ValueError("No appearances for that competition and season")

    totals = (
        # Own goals appear in the event feed but do not count as attempts.
        shots.remove(pl.col("is_own_goal"))
        .with_columns(pl.col("xg").cast(pl.Float64).fill_nan(None))
        .group_by(PLAYER_MATCH_KEY)
        .agg(
            xg=pl.col("xg").sum(),
            npxg=pl.when(pl.col("situation") == "Penalty")
            .then(0)
            .otherwise(pl.col("xg"))
            .sum(),
            events=pl.len(),
            scored=pl.col("xg").count(),
        )
    )
    # A shot by a player missing from the appearances makes the team total incomplete.
    unmatched = (
        totals.join(data.select(PLAYER_MATCH_KEY), on=PLAYER_MATCH_KEY, how="anti")
        .select(TEAM_MATCH_KEY)
        .unique()
        .with_columns(unmatched_team_shots=pl.lit(True))
    )
    complete = (pl.col("events").fill_null(0) == pl.col("shots")) & (
        pl.col("scored").fill_null(0) == pl.col("shots")
    )
    return (
        data.join(totals, on=PLAYER_MATCH_KEY, how="left", validate="1:1")
        .join(unmatched, on=TEAM_MATCH_KEY, how="left")
        .with_columns(
            pl.col("unmatched_team_shots").fill_null(False),
            pl.when(complete).then(pl.col("xg", "npxg").fill_null(0)),
        )
        .select(pl.col(name).cast(dtype) for name, dtype in PLAYER_MATCHES.items())
        .sort("date")
    )


def load_matches(cache: Path, competition: str, season: int) -> pl.DataFrame:
    """Load cached data using AutoScout's season end year."""
    league = LEAGUES.get(competition, competition)
    label = f"{season - 1}-{season}"
    stats = read_season(
        cache / ASSETS[0],
        league,
        label,
        [*PLAYER_MATCH_KEY, "position", *FIELDS],
        optional=(*APPEARANCE_DETAILS, *EXTRA_COUNTS),
    )
    shots = read_season(
        cache / ASSETS[1],
        league,
        label,
        [*PLAYER_MATCH_KEY, "situation", "xg", "is_own_goal"],
    )
    return player_matches(stats, shots)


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
        *EVENT_KEY, "team_id", "player_id", "type_id"
    )
    details = shots.with_columns(
        pl.col("player_id", "team_id").replace("", None)
    ).rename({"xg": "provider_xg", "xgot": "provider_xgot"})
    paired = attempts.join(details, on=EVENT_KEY, how="inner", validate="1:1")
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
        *EVENT_KEY, *[c for c in details.columns if c not in attempts.columns]
    )
    return stream.join(
        enriched, on=EVENT_KEY, how="left", validate="1:1", maintain_order="left"
    )


def load_events(cache: Path, competition: str, season: int) -> pl.DataFrame:
    """Load cached events in match order. Season is the ending year."""
    league = LEAGUES[competition]
    label = f"{season - 1}-{season}"
    raw = read_season(
        cache / event_asset(competition),
        league,
        label,
        [
            *EVENT_KEY,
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
    stream = opta.normalize(raw)
    if stream.select(pl.any_horizontal(pl.col(EVENT_KEY).is_null()).any()).item():
        raise ValueError("Missing match or event ID")

    stats, shot_file = ASSETS
    dates = (
        read_season(cache / stats, league, label, ["match_id", "match_date"])
        .select(
            "match_id",
            date=pl.col("match_date").cast(pl.String).str.slice(0, 10).str.to_date(),
        )
        .unique()
    )
    shots = read_season(
        cache / shot_file,
        league,
        label,
        [*EVENT_KEY, "team_id", "player_id", "type_id", *SHOT_FIELDS],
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
        .select(pl.col(name).cast(dtype) for name, dtype in EVENTS.items())
    )

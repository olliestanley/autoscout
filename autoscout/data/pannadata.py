"""Read Pannadata's consolidated Opta release into AutoScout tables."""

import json
import re
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import polars as pl

RELEASE = "https://api.github.com/repos/peteowen1/pannadata/releases/tags/opta-latest"
ASSETS = ("opta_player_stats.parquet", "opta_shot_events.parquet")
LEAGUES = {
    "eng1": "EPL",
    "spa1": "La_Liga",
    "ita1": "Serie_A",
    "ger1": "Bundesliga",
    "fra1": "Ligue_1",
}
KEY = ["match_id", "team_id", "player_id"]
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
FIELDS = {"match_date": "date", "team_name": "team", "player_name": "player", **COUNTS}


def event_asset(competition: str) -> str:
    return f"events_{LEAGUES[competition]}.parquet"


def refresh(cache: Path, *, events_for: str | None = None) -> None:
    """Refresh changed assets only. Stage all downloads before replacing files."""
    cache.mkdir(parents=True, exist_ok=True)
    stamp = cache / "release.json"
    previous = json.loads(stamp.read_text()) if stamp.exists() else {}
    with urlopen(RELEASE, timeout=30) as response:
        assets = {a["name"]: a for a in json.load(response)["assets"]}
    requested = ASSETS if events_for is None else (*ASSETS, event_asset(events_for))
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
    path: Path, competition: str, season: str, fields: list[str]
) -> pl.DataFrame:
    """Read selected fields from a Pannadata asset using provider league and season labels."""
    table = pl.scan_parquet(path)
    # Raw Opta stats use camelCase, the R dictionary uses snake_case.
    names = {
        re.sub(r"(?<!^)(?=[A-Z])", "_", c).lower(): c
        for c in table.collect_schema().names()
    }
    missing = set(["competition", "season", *fields]) - names.keys()
    if missing:
        raise ValueError(f"{path.name} missing columns: {sorted(missing)}")
    return (
        table.filter(
            (pl.col("competition") == competition) & (pl.col("season") == season)
        )
        .select(pl.col(names[c]).alias(c) for c in fields)
        .collect()
    )


def player_matches(stats: pl.DataFrame, shots: pl.DataFrame) -> pl.DataFrame:
    """Join scored shots to appearances. Unknown xG stays missing."""
    data = (
        stats.rename(FIELDS)
        .filter(pl.col("minutes").fill_nan(None) > 0)
        .with_columns(
            pl.col("date").cast(pl.String).str.slice(0, 10),
            pl.col(list(COUNTS.values())).fill_nan(None).fill_null(0),
        )
    )
    if data.is_empty():
        raise ValueError("No appearances for that competition and season")

    totals = (
        # Own goals appear in the event feed but do not count as attempts.
        shots.remove(pl.col("is_own_goal"))
        .with_columns(pl.col("xg").cast(pl.Float64).fill_nan(None))
        .group_by(KEY)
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
    team_key = KEY[:2]
    unmatched = (
        totals.join(data.select(KEY), on=KEY, how="anti")
        .select(team_key)
        .unique()
        .with_columns(unmatched_team_shots=pl.lit(True))
    )
    complete = (pl.col("events").fill_null(0) == pl.col("shots")) & (
        pl.col("scored").fill_null(0) == pl.col("shots")
    )
    return (
        data.join(totals, on=KEY, how="left", validate="1:1")
        .join(unmatched, on=team_key, how="left")
        .with_columns(
            pl.col("unmatched_team_shots").fill_null(False),
            pl.when(complete).then(pl.col("xg", "npxg").fill_null(0)),
        )
        .drop("events", "scored")
        .sort("date")
    )


def season_players(matches: pl.DataFrame) -> pl.DataFrame:
    """One row per player and club, within one competition-season."""
    keys = ["team_id", "player_id"]
    results = matches.group_by(keys).agg(
        pl.col(list(COUNTS.values())).sum(),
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
    teams = matches.group_by("match_id", "team_id").agg(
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


def load_matches(cache: Path, competition: str, season: int) -> pl.DataFrame:
    """Load cached data using AutoScout's season end year."""
    league = LEAGUES.get(competition, competition)
    label = f"{season - 1}-{season}"
    stats = read_season(cache / ASSETS[0], league, label, [*KEY, "position", *FIELDS])
    shots = read_season(
        cache / ASSETS[1], league, label, [*KEY, "situation", "xg", "is_own_goal"]
    )
    return player_matches(stats, shots)

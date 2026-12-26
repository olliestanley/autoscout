"""Read Pannadata's consolidated Opta release into AutoScout tables."""

import json
import re
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import pandas as pd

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


def refresh(cache: Path) -> None:
    """Refresh changed assets only. Stage both downloads before replacing files."""
    cache.mkdir(parents=True, exist_ok=True)
    stamp = cache / "release.json"
    previous = json.loads(stamp.read_text()) if stamp.exists() else {}
    with urlopen(RELEASE, timeout=30) as response:
        assets = {a["name"]: a for a in json.load(response)["assets"]}
    versions = {name: assets[name]["updated_at"] for name in ASSETS}
    with TemporaryDirectory(dir=cache) as tmp:
        for name in ASSETS:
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
        stamp.write_text(json.dumps(versions))


def _read(path: Path, competition: str, season: str, fields: list[str]) -> pd.DataFrame:
    import polars as pl

    table = pl.scan_parquet(path)
    # Raw Opta stats use camelCase, the R dictionary uses snake_case.
    names = {
        re.sub(r"(?<!^)(?=[A-Z])", "_", c).lower(): c
        for c in table.collect_schema().names()
    }
    missing = set(["competition", "season", *fields]) - names.keys()
    if missing:
        raise ValueError(f"{path.name} missing columns: {sorted(missing)}")
    selected = (
        table.filter(
            (pl.col("competition") == competition) & (pl.col("season") == season)
        )
        .select(pl.col(names[c]).alias(c) for c in fields)
        .collect()
    )
    return pd.DataFrame(selected.to_dict(as_series=False))


def player_matches(stats: pd.DataFrame, shots: pd.DataFrame) -> pd.DataFrame:
    """Join scored shots to appearances. Unknown xG stays missing."""
    data = stats.rename(columns=FIELDS).copy()
    data["date"] = data.date.astype(str).str[:10]
    data = data.loc[data.minutes > 0].copy()
    if data.empty:
        raise ValueError("No appearances for that competition and season")
    # Opta omits event counts when a player recorded none.
    for col in COUNTS.values():
        data[col] = data[col].fillna(0)
    shots = shots.assign(npxg=shots.xg.mask(shots.situation == "Penalty", 0))
    totals = shots.groupby(KEY).agg(
        xg=("xg", "sum"),
        npxg=("npxg", "sum"),
        events=("xg", "size"),
        scored=("xg", "count"),
    )
    # An unmatched shooter (e.g. a zero-minute substitute) would silently
    # lower the team total. Mark the side incomplete without losing the
    # other players' individual values.
    unmatched = totals.index.difference(data.set_index(KEY).index)
    data = data.merge(totals, on=KEY, how="left", validate="1:1")
    data["unmatched_team_shots"] = data.set_index(KEY[:2]).index.isin(
        unmatched.droplevel("player_id")
    )
    complete = data.events.fillna(0).eq(data.shots) & data.scored.fillna(0).eq(
        data.shots
    )
    for col in ["xg", "npxg"]:
        data[col] = data[col].fillna(0).where(complete)
    return data.drop(columns=["events", "scored"]).sort_values(
        "date", ignore_index=True
    )


def season_players(matches: pd.DataFrame) -> pd.DataFrame:
    """One row per player and club, within one competition-season."""
    keys = ["team_id", "player_id"]
    grouped = matches.groupby(keys)
    result = grouped[list(COUNTS.values())].sum()
    result[["player", "team"]] = grouped[["player", "team"]].last()
    result["games"] = grouped.size()
    for col in ["xg", "npxg"]:
        result[col] = grouped[col].sum().where(grouped[col].count() == result.games)
    starters = matches.loc[~matches.position.isin(["Substitute", ""])]
    roles = starters.groupby([*keys, "position"]).minutes.sum().reset_index()
    result["position"] = (
        roles.sort_values("minutes")
        .drop_duplicates(keys, keep="last")
        .set_index(keys)
        .position
    )
    result["passes_pct"] = (
        100 * result.passes_completed / result.passes.where(result.passes > 0)
    )
    return result.reset_index()


def team_matches(matches: pd.DataFrame) -> pd.DataFrame:
    """Return both perspectives of each match in chronological order."""
    grouped = matches.groupby(["match_id", "team_id"])
    teams = grouped.agg(
        date=("date", "first"), team=("team", "first"), xg_for=("xg", "sum")
    )
    teams["xg_for"] = teams.xg_for.where(
        (grouped.xg.count() == grouped.size()) & ~grouped.unmatched_team_shots.any()
    )
    teams = teams.reset_index()
    if not teams.groupby("match_id").size().eq(2).all():
        raise ValueError("Expected two teams per match")
    opponents = teams.groupby("match_id")[["team", "xg_for"]].transform(
        lambda group: group.iloc[::-1].to_numpy()
    )
    teams[["opponent", "xg_against"]] = opponents
    return teams.sort_values("date", ignore_index=True)


def load_matches(cache: Path, competition: str, season: int) -> pd.DataFrame:
    """Load cached data using AutoScout's season end year."""
    league = LEAGUES.get(competition, competition)
    label = f"{season - 1}-{season}"
    stats = _read(cache / ASSETS[0], league, label, [*KEY, "position", *FIELDS])
    shots = _read(cache / ASSETS[1], league, label, [*KEY, "situation", "xg"])
    return player_matches(stats, shots)

"""Build scouting profiles from one cached Pannadata season, without downloading."""

import argparse
from pathlib import Path

import polars as pl

from autoscout import events
from autoscout.data import opta, pannadata, season_players, season_positions
from autoscout.data.schema import PLAYER_SEASON_KEY
from autoscout.stats import stat_names


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("data/pannadata/cache"))
    parser.add_argument("--competition", choices=pannadata.LEAGUES, default="eng1")
    parser.add_argument("--season", type=int, required=True, help="Season end year")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    matches = pannadata.load_matches(args.cache, args.competition, args.season)
    stream = events.load(args.competition, args.season, cache=args.cache)
    audit = events.audit(stream, matches)
    incomplete = audit.filter(~pl.col("consistent")).select("match_id").unique()
    print(f"Matches excluded from event totals for both teams: {incomplete.height}")
    context = opta.with_link_context(stream)
    roles = season_positions(matches, context)
    complete = context.join(incomplete, on="match_id", how="anti")
    totals = events.player_stats(complete)
    # Keep season minutes intact. Missing matches invalidate affected event totals.
    profiles = season_players(matches, event_stats=totals).join(
        roles, on=PLAYER_SEASON_KEY, validate="1:1"
    )
    print(
        profiles.group_by("position_group")
        .agg(
            profiles=pl.len(),
            estimated=pl.col("estimated").sum(),
            with_xag=pl.col("xag").count(),
        )
        .sort("position_group")
    )
    print("Event creation columns", stat_names(source="event", category="creation"))
    output = (
        args.output
        or Path("data") / f"{args.competition}-{args.season}-profiles.parquet"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    profiles.write_parquet(output)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()

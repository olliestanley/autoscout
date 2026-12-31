"""AutoScout command line interface."""

import argparse
from pathlib import Path

from autoscout import events
from autoscout.data import pannadata as panna
from autoscout.data import season_players, team_matches


def main() -> None:
    cli = argparse.ArgumentParser(description="Football scouting and analytics")
    commands = cli.add_subparsers(required=True)
    parser = commands.add_parser(
        "download", help="Refresh Pannadata and export one competition-season"
    )
    parser.add_argument("--competition", default="eng1", choices=panna.LEAGUES)
    parser.add_argument("--season", type=int, required=True, help="Season end year")
    parser.add_argument("--offline", action="store_true", help="Reuse cached Parquets")
    parser.add_argument(
        "--events",
        action="store_true",
        help="Also export the full event stream as Parquet",
    )
    args = cli.parse_args()
    root = Path("data/pannadata")
    cache = root / "cache"
    if not args.offline:
        panna.refresh(cache, events_for=args.competition if args.events else None)
    games = panna.load_matches(cache, args.competition, args.season)
    players = season_players(games)
    teams = team_matches(games)
    output = root / args.competition / str(args.season)
    output.mkdir(parents=True, exist_ok=True)
    for name, table in [
        ("player_matches", games),
        ("players", players),
        ("team_matches", teams),
    ]:
        table.write_csv(output / f"{name}.csv")
    if args.events:
        stream = events.load(args.competition, args.season, cache=cache)
        stream.write_parquet(output / "events.parquet")
        report = events.audit(stream, games)
        report.write_csv(output / "event_coverage.csv")
        print(
            f"{stream.height:,} events from {stream['match_id'].n_unique()} matches, "
            f"{(~report['consistent']).sum()} team-match discrepancies"
        )
    missing = teams.filter(teams["xg_for"].is_null())["match_id"].n_unique()
    print(
        f"{output}: {games['match_id'].n_unique()} matches through {games['date'].max()!s}, {missing} matches with incomplete xG"
    )


if __name__ == "__main__":
    main()

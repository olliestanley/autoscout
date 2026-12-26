"""Refresh Pannadata and export one league-season."""

import argparse
from pathlib import Path

from autoscout.data import pannadata as panna


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--competition", default="eng1", choices=panna.LEAGUES)
    parser.add_argument("--season", type=int, required=True, help="Season end year")
    parser.add_argument("--offline", action="store_true", help="Reuse cached Parquets")
    args = parser.parse_args()
    root = Path("data/pannadata")
    cache = root / "cache"
    if not args.offline:
        panna.refresh(cache)
    games = panna.load_matches(cache, args.competition, args.season)
    players = panna.season_players(games)
    teams = panna.team_matches(games)
    output = root / args.competition / str(args.season)
    output.mkdir(parents=True, exist_ok=True)
    for name, table in [
        ("player_matches", games),
        ("players", players),
        ("team_matches", teams),
    ]:
        table.write_csv(output / f"{name}.csv")
    missing = teams.filter(teams["xg_for"].is_null())["match_id"].n_unique()
    print(
        f"{output}: {games['match_id'].n_unique()} matches through {games['date'].max()}, {missing} matches with incomplete xG"
    )


if __name__ == "__main__":
    main()

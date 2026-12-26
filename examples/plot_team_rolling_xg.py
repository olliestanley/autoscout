"""Plot a team's five-match xG averages from an exported team_matches.csv."""

import argparse
from pathlib import Path

import pandas as pd
from bokeh.io import output_file, save

from autoscout.vis import chart


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("team", help="Exact team name from the CSV")
    args = parser.parse_args()
    teams = pd.read_csv(args.csv)
    games = (
        teams.loc[teams.team == args.team].sort_values("date").reset_index(drop=True)
    )
    if len(games) < 5:
        parser.error("Need five matches. Check the team name and season.")
    # Keep gaps when any match in the window lacks a complete shot feed.
    columns = ["xg_for", "xg_against"]
    games[columns] = games[columns].rolling(5).mean()
    games["match"] = games.index + 1
    plot = chart.lines(
        games,
        x_columns=["match", "match"],
        y_columns=columns,
        colors=["#1f77b4", "#d62728"],
        legend_labels=["xG created", "xG conceded"],
        title=f"{args.team} · Five-match rolling xG",
        x_axis_label="Match",
        y_axis_label="xG per match",
    )
    output_file(str(args.csv.with_name("rolling_xg.html")))
    save(plot)


if __name__ == "__main__":
    main()

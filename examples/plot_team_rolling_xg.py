"""Plot a team's five-match xG averages from an exported team_matches.csv."""

import argparse
from pathlib import Path

import polars as pl
from bokeh.io import save
from bokeh.plotting import figure
from bokeh.resources import INLINE


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("team", help="Exact team name from the CSV")
    args = parser.parse_args()
    games = pl.read_csv(args.csv).filter(pl.col("team") == args.team).sort("date")
    if games.height < 5:
        parser.error("Need five matches. Check the team name and season.")
    # Keep gaps when any match in the window lacks a complete shot feed.
    columns = ["xg_for", "xg_against"]
    games = games.with_columns(pl.col(columns).rolling_mean(5)).with_row_index(
        "match", offset=1
    )
    title = f"{args.team} · Five-match rolling xG"
    plot = figure(title=title)
    plot.xaxis.axis_label = "Match"
    plot.yaxis.axis_label = "xG per match"
    matches = games["match"].to_numpy()
    plot.line(
        matches, games["xg_for"].to_numpy(), color="#1f77b4", legend_label="xG created"
    )
    plot.line(
        matches,
        games["xg_against"].to_numpy(),
        color="#d62728",
        legend_label="xG conceded",
    )
    output = args.csv.with_name("rolling_xg.html")
    save(plot, filename=output, title=title, resources=INLINE)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()

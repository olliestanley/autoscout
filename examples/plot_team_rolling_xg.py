"""Plot a team's five-match xG averages from an exported team_matches.csv."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import polars as pl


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
    fig, ax = plt.subplots(figsize=(10, 4), layout="constrained")
    for name, label, color in [
        ("xg_for", "Created", "#167062"),
        ("xg_against", "Conceded", "#b24132"),
    ]:
        ax.plot(
            games["match"].to_numpy(),
            games[name].to_numpy(),
            label=label,
            color=color,
            linewidth=2,
        )
    ax.set(
        title=f"{args.team} · Five-match rolling xG",
        xlabel="Match",
        ylabel="xG per match",
        ylim=(0, None),
    )
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False)
    output = args.csv.with_name("rolling_xg.png")
    fig.savefig(output, dpi=150)
    plt.close(fig)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()

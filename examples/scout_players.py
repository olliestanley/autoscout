"""Find similar players and save a radar for the leading npxG-per-90 player."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import polars as pl

from autoscout.preprocess import adjust_per_90
from autoscout.search import search_similar
from autoscout.vis.radar import plot_radar


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="Exported players.csv")
    args = parser.parse_args()

    features = [
        "npxg",
        "shots",
        "key_passes",
        "touches_att_pen_area",
        "ball_recoveries",
    ]
    players = (
        pl.read_csv(args.csv)
        .filter(
            pl.col("minutes") >= 450,
            (pl.col("position") != "Goalkeeper").fill_null(True),
        )
        .drop_nulls(features)
    )
    if players.height < 2:
        parser.error("Need at least two eligible players with complete stats.")

    rates = adjust_per_90(players, features)
    target = rates["npxg"].arg_max()
    assert target is not None
    print("Closest profiles, including the reference player")
    print(
        search_similar(rates, features, target, num=6).select(
            "player", "team", *features
        )
    )

    position = rates[target, "position"]
    same_role = rates.filter(pl.col("position") == position) if position else rates
    peers = same_role if same_role.height >= 2 else rates
    _, fig, ax = plot_radar(
        rates, features, target, index_compare="median", peers=peers
    )
    ax.legend(loc="upper right")
    fig.suptitle(f"{rates[target, 'player']} · Per 90 minutes")
    output = args.csv.with_name("player_radar.png")
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()

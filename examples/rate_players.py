"""Print style ratings for outfield players with at least 450 minutes."""

import argparse
import json
from pathlib import Path

import polars as pl

from autoscout.analyse import estimate_style_ratings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="Exported players.csv")
    parser.add_argument("config", type=Path, help="JSON file mapping ratings to stats")
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    if not config:
        parser.error("The rating config must define at least one rating.")

    features = list(
        dict.fromkeys(column for columns in config.values() for column in columns)
    )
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

    ratings = estimate_style_ratings(players, config)
    rating_columns = [f"{name}_rating" for name in config]
    print(
        ratings.select("player", "team", *rating_columns).sort(
            rating_columns[0], descending=True
        )
    )


if __name__ == "__main__":
    main()

"""Print style ratings for outfield players with at least 450 minutes."""

import argparse
import json
from pathlib import Path

import polars as pl

from autoscout.analyse import StyleRatings
from autoscout.stats import STATS


def eligible_players(path: Path, features: list[str]) -> pl.DataFrame:
    return (
        pl.read_csv(path)
        .filter(
            pl.col("minutes") >= 450,
            (pl.col("position") != "Goalkeeper").fill_null(True),
        )
        .drop_nulls(features)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="Exported players.csv")
    parser.add_argument("config", type=Path, help="JSON file mapping ratings to stats")
    parser.add_argument("--reference", type=Path, help="Optional reference players.csv")
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    if not config:
        parser.error("The rating config must define at least one rating.")

    features = list(
        dict.fromkeys(column for columns in config.values() for column in columns)
    )
    invalid = [k for k in features if k not in STATS or not STATS[k].per_90]
    if invalid:
        parser.error(f"Expected registered per-90 features, got {invalid}")
    players = eligible_players(args.csv, features)
    reference = (
        players
        if args.reference is None
        else eligible_players(args.reference, features)
    )
    if reference.height < 2:
        parser.error(
            "Need at least two eligible reference players with complete stats."
        )
    if players.is_empty():
        parser.error("No eligible players to rate.")

    model = StyleRatings.fit(reference, config)
    ratings = model.transform(players)
    rating_columns = [f"{name}_rating" for name in config]
    print(
        ratings.select("player", "team", *rating_columns).sort(
            rating_columns[0], descending=True
        )
    )


if __name__ == "__main__":
    main()

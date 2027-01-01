"""Compare one player-club profile with peers and save a per-90 radar."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import polars as pl

from autoscout.percentiles import percentiles
from autoscout.preprocess import adjust_per_90
from autoscout.search import search_similar
from autoscout.stats import STATS
from autoscout.util import get_record
from autoscout.vis.radar import plot_radar


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "path", type=Path, help="players.csv or event_profiles.py output"
    )
    parser.add_argument(
        "--player-id", help="Defaults to the eligible outfield npxG/90 leader"
    )
    parser.add_argument("--team-id", help="Disambiguate transfers")
    parser.add_argument("--min-minutes", type=int, default=450)
    args = parser.parse_args()
    if args.team_id and not args.player_id:
        parser.error("--team-id requires --player-id")
    if args.min_minutes < 0:
        parser.error("Use a non-negative minutes cutoff")
    profiles = (
        pl.read_parquet(args.path)
        if args.path.suffix == ".parquet"
        else pl.read_csv(
            args.path, schema_overrides={"team_id": pl.String, "player_id": pl.String}
        )
    )
    role = "position_group" if "position_group" in profiles.columns else "position"
    eligible = profiles.filter(
        pl.col("minutes") >= args.min_minutes, pl.col(role).is_not_null()
    )
    outfield = [
        "npxg",
        "shots",
        "key_passes",
        "touches_att_pen_area",
        "ball_recoveries",
    ]
    outfield.extend(
        k for k in ("progressive_passes", "xag", "sca") if k in profiles.columns
    )
    if args.player_id:
        key = {"player_id": args.player_id}
        if args.team_id:
            key["team_id"] = args.team_id
        try:
            selected = get_record(profiles, key)
        except ValueError as exc:
            parser.error(str(exc))
    else:
        selected = (
            eligible.filter(~pl.col(role).is_in(["GK", "Goalkeeper"]))
            .drop_nulls(outfield)
            .sort(pl.col("npxg") / pl.col("minutes"), descending=True)
            .head(1)
        )
    if selected.is_empty() or selected[role][0] is None:
        parser.error("No classified player found")
    position = selected[role][0]
    if position in ("GK", "Goalkeeper"):
        features = [
            "saves",
            "keeper_throws",
            "high_claims_won",
            "keeper_sweeps",
            "goal_kicks",
        ]
    else:
        features = outfield
    if any(k not in profiles.columns for k in features):
        parser.error("Re-export the season to include the latest statistics")
    if selected.drop_nulls(features).is_empty():
        parser.error("The requested profile has incomplete measurements")
    # A transferred player should never be one of their own comparisons.
    peers = eligible.filter(
        pl.col(role) == position, pl.col("player_id") != selected["player_id"][0]
    )
    if peers.drop_nulls(features).height < 2:
        parser.error(
            "Need at least two complete same-role peers. Try lowering --min-minutes."
        )
    target = adjust_per_90(selected, features)
    rates = adjust_per_90(peers, features)
    ranked = percentiles(target, features, reference=rates, include_counts=True)
    print(selected.select("player", "team", "player_id", "team_id", role, "minutes"))
    print(
        pl.DataFrame(
            {
                "Metric": [STATS[f].label for f in features],
                "Per 90": [ranked[f][0] for f in features],
                "Percentile": [ranked[f + "_percentile"][0] for f in features],
                "Peers": [ranked[f + "_peers"][0] for f in features],
            }
        )
    )
    nearest = search_similar(
        target,
        features,
        0,
        reference=rates,
        by=role,
        weights={features[0]: 2.0},
        exclude_self=True,
        include_distance=True,
    )
    print(nearest.select("player", "team", "minutes", "distance"))
    _, fig, ax = plot_radar(
        target,
        features,
        0,
        index_compare="median",
        peers=rates,
        columns_display=[STATS[f].label for f in features],
    )
    ax.legend(loc="upper right")
    fig.suptitle(f"{selected['player'][0]} · {position} peers · Per 90 minutes")
    output = args.path.with_name("player_radar.png")
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()

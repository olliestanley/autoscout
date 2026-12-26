"""
Load and preprocess player and team data from tabular (CSV) format.
"""

import itertools
from collections.abc import Sequence

import polars as pl


def combine_data(
    dataframes: Sequence[pl.DataFrame],
    retain_nans: bool = False,
) -> pl.DataFrame:
    """
    Stack rows from tabular datasets, for example to form a single DataFrame of
    datapoints from multiple competitions, or different seasons of one competition.

    Args:
        dataframes: Sequence of individual datasets.
        retain_nans: Include columns which are not present in all individual datasets
            in the final output data.

    Return:
        Combined data.
    """

    if not dataframes:
        raise ValueError("Expected at least one DataFrame")
    if retain_nans:
        return pl.concat(dataframes, how="diagonal_relaxed")

    shared = set.intersection(*(set(frame.columns) for frame in dataframes))
    columns = [column for column in dataframes[0].columns if column in shared]
    return pl.concat(
        [frame.select(columns) for frame in dataframes], how="vertical_relaxed"
    )


def clamp_by_percentiles(
    data: pl.DataFrame,
    columns: Sequence[str],
    alpha: float = 0.05,
) -> pl.DataFrame:
    """
    Clamp values in `columns` within `data` to within percentiles `alpha` and
    `1 - alpha`.

    Args:
        data: DataFrame to clamp values within.
        columns: Columns to apply clamping to.
        alpha: Percentile to clamp at.

    Returns:
        DataFrame with selected columns clamped.
    """

    values = pl.col(columns).cast(pl.Float64).fill_nan(None)
    return data.with_columns(
        values.clip(
            values.quantile(alpha, interpolation="linear"),
            values.quantile(1 - alpha, interpolation="linear"),
        )
    )


def adjust_per_90(
    data: pl.DataFrame,
    columns: Sequence[str],
) -> pl.DataFrame:
    """
    Adjust selected columns from the given DataFrame to be per 90 minutes played.

    Args:
        data: DataFrame to adjust from.
        columns: Columns to apply adjustment to.

    Returns:
        Adjusted DataFrame.
    """

    return data.with_columns((pl.col(columns) / pl.col("minutes")) * 90)


def adjust_defensive_stats(
    player_matches: pl.DataFrame,
    team_possession: pl.DataFrame,
    columns: Sequence[str],
) -> pl.DataFrame:
    """Append `padj_<stat>` columns to player match counts.

    Team possession must have one row per `match_id` and `team_id`, with
    `possession_pct` expressed on a 0–100 scale. Multiply each count by
    `2 / (1 + exp(-0.1 * (possession_pct - 50)))`. At 50% possession the
    factor is 1. Missing possession produces null adjustments.
    """
    keys = ["match_id", "team_id"]
    possession = team_possession.select(
        *keys, pl.col("possession_pct").cast(pl.Float64).fill_nan(None)
    )
    if possession.filter(~pl.col("possession_pct").is_between(0, 100)).height:
        raise ValueError("possession_pct must be between 0 and 100")

    factors = (
        player_matches.select(keys)
        .join(possession, on=keys, how="left", validate="m:1", maintain_order="left")
        .select(2 / (1 + (-0.1 * (pl.col("possession_pct") - 50)).exp()))
        .to_series()
    )
    return player_matches.with_columns(
        (pl.col(columns).cast(pl.Float64).fill_nan(None) * factors).name.prefix("padj_")
    )


def filter_categories(
    data: pl.DataFrame,
    stats_config: dict[str, Sequence[str]],
    categories: str | Sequence[str],
    retain: bool = True,
) -> pl.DataFrame:
    """
    Filter the statistics (columns) in a DataFrame based on their category.

    Args:
        data: DataFrame to filter.
        stats_config: Config defining categories and their associated statistics.
        categories: Categories to filter.
        retain: If `True`, keep statistics included in given categories. If `False`,
            drop statistics included in given categories.

    Returns:
        New DataFrame with filtering criteria applied.
    """

    if isinstance(categories, str):
        categories = [categories]

    stats = list(
        itertools.chain.from_iterable(
            v for k, v in stats_config.items() if k in categories
        )
    )

    return data.select(stats) if retain else data.drop(stats, strict=False)

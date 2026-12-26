"""
Load and preprocess player and team data from tabular (CSV) format.
"""

import itertools
from collections.abc import Callable, Sequence

import numpy as np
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


def rolling(
    data: pl.DataFrame,
    columns: Sequence[str],
    roll_length: int = 10,
    min_periods: int = 5,
    reduction: str = "mean",
    dropna: bool = True,
) -> pl.DataFrame:
    """
    Include a rolling column derived from those in `columns`. Names of rolling columns
    are given by original column name with `f"_roll_{reduction}"` appended.

    Args:
        data: DataFrame to roll columns within.
        columns: Columns to apply rolling to.
        roll_length: Number of values to roll across.
        min_periods: Accept fewer periods than `roll_length` to start producing non-NaN
            values. Only recommended if `reduction` is `"mean"`.
        reduction: How to reduce rolling values. Supports "mean" and "sum".
        dropna: Drop rows containing NaN values in the new roll columns.

    Returns:
        Copy of `data` with additional rolling columns.
    """

    columns_roll = [f"{col}_roll_{reduction}" for col in columns]
    expressions = []
    for column, output in zip(columns, columns_roll, strict=True):
        values = pl.col(column).cast(pl.Float64).fill_nan(None)
        roll = values.rolling_sum if reduction == "sum" else values.rolling_mean
        expressions.append(
            roll(roll_length, min_samples=min_periods).backward_fill().alias(output)
        )

    result = data.with_columns(expressions)
    return result.drop_nulls(columns_roll) if dropna else result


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


def adjust_possession_def(targets: np.ndarray, possessions: np.ndarray) -> np.ndarray:
    """
    Adjust `targets` for `possessions`, where targets is a matrix of defensive stats.
    Defensive stats are harder to accrue with more possession, so the output values are
    larger than the inputs when possession is above 50 and lower when it is below 50.

    See `adjust_possession` for the easiest way to apply this to a `DataFrame`.

    Args:
        targets: Data to adjust for possession, 2D numbers.
        possessions: Relevant possession values, 1D numbers in the range [0, 100].

    Returns:
        Possession-adjusted version of `targets`.
    """

    p_delta = possessions - 50
    exp = np.expand_dims(np.power(np.e, -0.1 * p_delta), 1)
    adjusted = targets * (2 / (1 + exp))
    return adjusted


def adjust_possession(
    data_player: pl.DataFrame,
    data_team: pl.DataFrame,
    columns: Sequence[str],
    adjust_fn: Callable[[np.ndarray, np.ndarray], np.ndarray] = adjust_possession_def,
) -> pl.DataFrame:
    """
    Adjust selected columns from the given DataFrame for the level of possession
    enjoyed by the relevant team. This is designed to adjust player statistics, as it
    is fairly trivial to adjust team statistics. Match level data, not aggregate, is
    required.

    This function is dependent on lining up the correct player and team datasets. It
    will match a game in `data_player` to a game in `data_team` via two checks. First,
    `date` column being equal. Second, `squad` in `data_player` being equal to `name`
    in `data_team`. So `date` must be present in both DataFrames, `squad` must be in
    `data_player`, and `name` must be in `data_team` for this function to work.

    Args:
        data_player: DataFrame of player data where rows are matches played by the
            player.
        data_team: DataFrame of team data where rows are matches played by the team.
        columns: Columns to apply adjustments to.
        adjust_fn: Define the exact transformation to use as a possession adjustment.

    Returns:
        Adjusted DataFrame.
    """

    team_possessions = data_player.select("date", "squad").join(
        data_team.select("date", "name", "possession").unique(
            subset=["date", "name"], keep="first"
        ),
        left_on=["date", "squad"],
        right_on=["date", "name"],
        how="left",
        maintain_order="left",
    )["possession"]

    values = adjust_fn(
        data_player.select(columns).to_numpy(), team_possessions.to_numpy()
    )
    return data_player.with_columns(
        pl.DataFrame(values, schema=[f"padj_{col}" for col in columns], orient="row")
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

"""
Load and preprocess player and team data from tabular (CSV) format.
"""

from collections.abc import Sequence

import polars as pl


def clamp_by_percentiles(
    data: pl.DataFrame,
    columns: Sequence[str],
    alpha: float = 0.05,
    *,
    reference: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """
    Clamp values in `columns` within `data` to within percentiles `alpha` and
    `1 - alpha`.

    Args:
        data: DataFrame to clamp values within.
        columns: Columns to apply clamping to.
        alpha: Percentile to clamp at.
        reference: Optional population for fitting the bounds.

    Returns:
        DataFrame with selected columns clamped.
    """

    if not 0 <= alpha <= 0.5:
        raise ValueError("alpha must be between 0 and 0.5")
    pool = data if reference is None else reference
    result = []
    for name in columns:
        values = pl.col(name).cast(pl.Float64)
        valid = values.filter(values.is_finite())
        lower, upper = pool.select(
            valid.quantile(alpha, interpolation="linear").alias("lower"),
            valid.quantile(1 - alpha, interpolation="linear").alias("upper"),
        ).row(0)
        if lower is None:
            raise ValueError(f"No finite reference values for {name}")
        result.append(values.fill_nan(None).clip(lower, upper))
    return data.with_columns(result)


def adjust_per_90(
    data: pl.DataFrame,
    columns: Sequence[str],
) -> pl.DataFrame:
    """
    Adjust selected totals per 90. Non-positive or non-finite minutes yield null.

    Args:
        data: DataFrame to adjust from.
        columns: Columns to apply adjustment to.

    Returns:
        Adjusted DataFrame.
    """

    minutes = pl.col("minutes").cast(pl.Float64)
    return data.with_columns(
        pl.when(minutes.is_finite() & (minutes > 0)).then(
            pl.col(columns) / minutes * 90
        )
    )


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
        dict.fromkeys(
            name
            for key, names in stats_config.items()
            if key in categories
            for name in names
        )
    )
    return data.select(stats) if retain else data.drop(stats, strict=False)

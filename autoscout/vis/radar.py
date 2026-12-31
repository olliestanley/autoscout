from collections.abc import Sequence
from math import isfinite

import matplotlib as mpl
import polars as pl
from mplsoccer import Radar

from autoscout.util import Record, get_record
from autoscout.vis import constant


def plot_radar(
    data: pl.DataFrame,
    columns: Sequence[str],
    index: Record,
    index_compare: Record | None = None,
    columns_display: Sequence[str] | None = None,
    lower_is_better: Sequence[str] | None = None,
    min_values: Sequence[float] | str = "auto",
    max_values: Sequence[float] | str = "auto",
    *,
    peers: pl.DataFrame | None = None,
    **kwargs,
) -> tuple[Radar, mpl.figure.Figure, mpl.axes.Axes]:
    """
    Plot a radar chart in `matplotlib` for a single row (team or player) in `data`,
    using specified `columns`. Automatic limits use the 5th and 95th percentiles
    of the reference group.

    Args:
        data: Full DataFrame.
        columns: Names of columns to include in the chart.
        index: Index of the row to plot data for. Can be integer index, or name of
            player or team.
        index_compare: Index of the second row to plot data for. Follows the same
            behaviour as `index`, but can be `None` for a non-comparison radar.
            Use "average" or "median" to compare against the reference group.
        columns_display: Display names to replace column names with on the chart.
        lower_is_better: Names of columns for which lower should be considered better
            for the radar chart.
        min_values: Min value to display on the chart for each column.
        max_values: Max value to display on the chart for each column.
        peers: Optional reference group with the same metric columns and units.
            Defaults to `data`.
        **kwargs: Passed to `mplsoccer.Radar.__init__()`.

    Returns:
        Tuple of Radar, PyPlot Figure, and PyPlot Axes.
    """

    columns = list(columns)
    labels = columns if columns_display is None else list(columns_display)
    if columns_display is not None:
        mapper = dict(zip(columns, labels, strict=True))
        if lower_is_better:
            lower_is_better = [mapper[column] for column in lower_is_better]

    reference = data if peers is None else peers
    metrics = pl.col(columns).cast(pl.Float64)
    reference = reference.select(pl.when(metrics.is_finite()).then(metrics))
    auto_min = isinstance(min_values, str) and min_values == "auto"
    auto_max = isinstance(max_values, str) and max_values == "auto"
    if auto_min:
        min_values = reference.select(
            metrics.quantile(0.05, interpolation="linear")
        ).row(0)
    if auto_max:
        max_values = reference.select(
            metrics.quantile(0.95, interpolation="linear")
        ).row(0)
    if isinstance(min_values, str) or isinstance(max_values, str):
        raise ValueError('Radar limits must be numeric sequences or "auto"')

    lower_limits = []
    upper_limits = []
    for column, lower, upper in zip(columns, min_values, max_values, strict=True):
        if lower is None or upper is None or not (isfinite(lower) and isfinite(upper)):
            raise ValueError(f"Expected finite radar limits for {column}")
        if lower == upper and auto_min and auto_max:
            # Give constant metrics a small range so the polygon can still be drawn.
            padding = max(abs(lower) * 0.05, 0.05)
            lower -= padding
            upper += padding
        lower_limits.append(lower)
        upper_limits.append(upper)

    values = get_record(data, index).select(columns).row(0)
    values_compare = None
    if index_compare == "average":
        values_compare = reference.select(metrics.mean()).row(0)
    elif index_compare == "median":
        values_compare = reference.select(metrics.median()).row(0)
    elif index_compare is not None:
        values_compare = get_record(data, index_compare).select(columns).row(0)

    if values_compare is not None and any(
        value is None or not isfinite(value) for value in values_compare
    ):
        raise ValueError("Expected finite comparison values for all radar metrics")

    radar = Radar(
        params=labels,
        min_range=lower_limits,
        max_range=upper_limits,
        lower_is_better=lower_is_better,
        **kwargs,
    )

    fig, ax = radar.setup_axis(figsize=(10, 10))

    radar.draw_circles(
        ax=ax, facecolor=constant.RADAR_COLOURS[0], edgecolor=constant.RADAR_COLOURS[1]
    )

    if values_compare is not None:
        radar.draw_radar_compare(
            values,
            values_compare,
            ax=ax,
            kwargs_radar={
                "facecolor": constant.RADAR_COLOURS[2],
                "alpha": 0.5,
                "label": "Selected player or team",
            },
            kwargs_compare={
                "facecolor": constant.RADAR_COLOURS[4],
                "alpha": 0.5,
                "label": "Peer median"
                if index_compare == "median"
                else str(index_compare),
            },
        )

    else:
        radar.draw_radar(
            values,
            ax=ax,
            kwargs_radar={"facecolor": constant.RADAR_COLOURS[2], "alpha": 0.5},
            kwargs_rings={"facecolor": constant.RADAR_COLOURS[3], "alpha": 0.5},
        )

    radar.draw_range_labels(ax=ax)
    radar.draw_param_labels(ax=ax, offset=0.5)

    return radar, fig, ax

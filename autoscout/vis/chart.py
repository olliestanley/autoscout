import numpy as np
import polars as pl
from bokeh.models import ColumnDataSource, Range1d
from bokeh.plotting import figure
from bokeh.plotting._figure import figure as Figure
from bokeh.transform import factor_cmap


def scatter(
    data: pl.DataFrame,
    x: str,
    y: str,
    size: str | None = None,
    color: str | None = None,
    palette: list | None = None,
    legend: bool = True,
    marker: str = "circle",
    **kwargs,
) -> Figure:
    """
    Plot a scatter chart based on `data`, with axes `x` and `y`.

    Args:
        data: DataFrame containing all input data.
        x: Column name for x variable.
        y: Column name for y variable.
        size: Column name determining size of scatter points.
        color: Column name determining color of scatter points.
        palette: Color palette for scatter points. Required if `color` is specified.
        legend: Include legend for colors.
        marker: Column name determining marker of scatter points.
        **kwargs: Passed to bokeh figure. Can alter plot size, title, axis labels, etc.

    Returns:
        Bokeh Figure used for chart.
    """

    x_values = data[x].cast(pl.Float64).drop_nulls().to_numpy()
    x_range = Range1d(float(np.nanmin(x_values)), float(np.nanmax(x_values)) + 5)
    plot: Figure = figure(x_range=x_range, **kwargs)

    source = ColumnDataSource({column.name: column.to_numpy() for column in data})

    scatter_args = {
        "x": x,
        "y": y,
        "size": size or 5,
        "marker": marker,
        "source": source,
    }

    if color:
        if not palette:
            raise ValueError("Must pass `palette` with `color`")

        factors = data[color].unique(maintain_order=True).to_list()
        cmap = factor_cmap(color, palette=palette, factors=factors)

        scatter_args["color"] = cmap  # type: ignore[assignment]

        if legend:
            scatter_args["legend_field"] = color

    plot.scatter(**scatter_args)  # type: ignore[arg-type]

    return plot

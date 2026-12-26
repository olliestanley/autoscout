"""Tests for Bokeh scatter charts."""

import polars as pl
import pytest
from bokeh.models import Scatter

from autoscout.vis import chart


@pytest.fixture
def chart_data():
    return pl.DataFrame(
        {
            "x": [1, 4, 7],
            "y": [9, 1, 4],
            "category": ["B", "A", "B"],
            "size": [5, 10, 15],
        }
    )


def test_scatter_plots_requested_coordinates(chart_data):
    plot = chart.scatter(chart_data, x="x", y="y", title="Player profiles")

    (renderer,) = plot.renderers
    assert isinstance(renderer.glyph, Scatter)
    assert (renderer.glyph.x, renderer.glyph.y) == ("x", "y")
    assert renderer.glyph.size == 5
    assert renderer.glyph.marker == "circle"
    assert {
        name: values.tolist() for name, values in renderer.data_source.data.items()
    } == (chart_data.to_dict(as_series=False))
    assert plot.title.text == "Player profiles"


@pytest.mark.parametrize("legend", [True, False])
def test_scatter_maps_size_marker_and_color(chart_data, legend):
    plot = chart.scatter(
        chart_data,
        x="x",
        y="y",
        size="size",
        marker="square",
        color="category",
        palette=["red", "blue"],
        legend=legend,
    )

    (renderer,) = plot.renderers
    assert renderer.glyph.size == "size"
    assert renderer.glyph.marker == "square"
    color = renderer.glyph.fill_color
    assert color.field == "category"
    assert color.transform.factors == ["B", "A"]
    assert color.transform.palette == ["red", "blue"]
    if legend:
        (item,) = plot.legend[0].items
        assert item.label.field == "category"
        assert item.renderers == [renderer]
    else:
        assert not plot.legend


def test_scatter_color_requires_palette(chart_data):
    with pytest.raises(ValueError, match="Must pass `palette` with `color`"):
        chart.scatter(chart_data, x="x", y="y", color="category")

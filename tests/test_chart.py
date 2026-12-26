"""
Unit tests for autoscout.vis.chart module.
"""

import polars as pl
import pytest
from bokeh.plotting._figure import figure as Figure

from autoscout.vis import chart


@pytest.fixture
def chart_data() -> pl.DataFrame:
    """Sample data for chart tests."""
    return pl.DataFrame(
        {
            "x": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            "y1": [1, 4, 9, 16, 25, 36, 49, 64, 81, 100],
            "category": ["A", "A", "B", "B", "C", "C", "D", "D", "E", "E"],
            "size": [5, 10, 15, 20, 25, 30, 35, 40, 45, 50],
        }
    )


class TestScatter:
    """Tests for chart.scatter function."""

    def test_scatter_returns_figure(self, chart_data):
        """Should return a Bokeh Figure."""
        result = chart.scatter(chart_data, x="x", y="y1")

        assert isinstance(result, Figure)

    def test_scatter_basic(self, chart_data):
        """Should create basic scatter chart."""
        result = chart.scatter(chart_data, x="x", y="y1")

        assert result is not None

    def test_scatter_with_size(self, chart_data):
        """Should accept size column."""
        result = chart.scatter(chart_data, x="x", y="y1", size="size")

        assert result is not None

    def test_scatter_with_color(self, chart_data):
        """Should accept color column with palette."""
        result = chart.scatter(
            chart_data,
            x="x",
            y="y1",
            color="category",
            palette=["red", "blue", "green", "orange", "purple"],
        )

        assert result is not None

    def test_scatter_color_requires_palette(self, chart_data):
        """Should raise error when color specified without palette."""
        with pytest.raises(ValueError, match="Must pass `palette` with `color`"):
            chart.scatter(chart_data, x="x", y="y1", color="category")

    def test_scatter_with_marker(self, chart_data):
        """Should accept different marker types."""
        result = chart.scatter(chart_data, x="x", y="y1", marker="square")

        assert result is not None

    def test_scatter_without_legend(self, chart_data):
        """Should work without legend."""
        result = chart.scatter(
            chart_data,
            x="x",
            y="y1",
            color="category",
            palette=["red", "blue", "green", "orange", "purple"],
            legend=False,
        )

        assert result is not None

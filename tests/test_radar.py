"""
Unit tests for autoscout.vis.radar module.
"""

import matplotlib as mpl
import matplotlib.pyplot as plt
import polars as pl
import pytest
from mplsoccer import Radar

from autoscout.vis import radar


@pytest.fixture
def radar_data() -> pl.DataFrame:
    """Sample data for radar chart tests."""
    return pl.DataFrame(
        {
            "player": ["Alice", "Bob", "Charlie", "Diana", "Eve"],
            "team": ["Team A", "Team A", "Team B", "Team B", "Team C"],
            "position": ["FW", "FW", "MF", "DF", "GK"],
            "minutes": [1800, 1620, 1350, 2700, 2520],
            "goals": [15, 12, 8, 2, 0],
            "assists": [6, 9, 12, 3, 1],
            "shots": [60, 50, 40, 10, 2],
            "tackles": [15, 20, 55, 120, 10],
            "interceptions": [8, 12, 30, 80, 5],
        }
    )


@pytest.fixture(autouse=True)
def close_figures():
    """Close all matplotlib figures after each test."""
    yield
    plt.close("all")


class TestPlotRadar:
    """Tests for radar.plot_radar function."""

    def test_returns_tuple(self, radar_data):
        """Should return tuple of (Radar, Figure, Axes)."""
        result = radar.plot_radar(
            radar_data,
            columns=["goals", "assists", "tackles"],
            index="Alice",
        )

        assert isinstance(result, tuple)
        assert len(result) == 3

    def test_returns_radar_object(self, radar_data):
        """First element should be mplsoccer Radar."""
        r, fig, ax = radar.plot_radar(
            radar_data,
            columns=["goals", "assists", "tackles"],
            index="Alice",
        )

        assert isinstance(r, Radar)

    def test_returns_figure(self, radar_data):
        """Second element should be matplotlib Figure."""
        r, fig, ax = radar.plot_radar(
            radar_data,
            columns=["goals", "assists", "tackles"],
            index="Alice",
        )

        assert isinstance(fig, mpl.figure.Figure)

    def test_returns_axes(self, radar_data):
        """Third element should be matplotlib Axes."""
        r, fig, ax = radar.plot_radar(
            radar_data,
            columns=["goals", "assists", "tackles"],
            index="Alice",
        )

        assert isinstance(ax, mpl.axes.Axes)

    def test_with_integer_index(self, radar_data):
        """Should work with integer index."""
        r, fig, ax = radar.plot_radar(
            radar_data,
            columns=["goals", "assists", "tackles"],
            index=0,
        )

        assert r is not None

    def test_with_comparison_player(self, radar_data):
        """Should work with comparison player."""
        r, fig, ax = radar.plot_radar(
            radar_data,
            columns=["goals", "assists", "tackles"],
            index="Alice",
            index_compare="Bob",
        )

        assert r is not None

    def test_with_comparison_average(self, radar_data):
        """Should work with 'average' comparison."""
        r, fig, ax = radar.plot_radar(
            radar_data,
            columns=["goals", "assists", "tackles"],
            index="Alice",
            index_compare="average",
        )

        assert r is not None

    def test_with_display_names(self, radar_data):
        """Should accept custom display names for columns."""
        r, fig, ax = radar.plot_radar(
            radar_data,
            columns=["goals", "assists", "tackles"],
            index="Alice",
            columns_display=["Goals Scored", "Assists Made", "Tackles Won"],
        )

        assert r is not None

    def test_with_lower_is_better(self, radar_data):
        """Should accept lower_is_better columns."""
        r, fig, ax = radar.plot_radar(
            radar_data,
            columns=["goals", "assists", "tackles"],
            index="Alice",
            lower_is_better=["tackles"],
        )

        assert r is not None

    def test_with_manual_min_max(self, radar_data):
        """Should accept manual min/max values."""
        r, fig, ax = radar.plot_radar(
            radar_data,
            columns=["goals", "assists", "tackles"],
            index="Alice",
            min_values=[0, 0, 0],
            max_values=[20, 15, 150],
        )

        assert r is not None

    def test_auto_min_max(self, radar_data):
        """Should calculate min/max automatically with 'auto'."""
        r, fig, ax = radar.plot_radar(
            radar_data,
            columns=["goals", "assists", "tackles"],
            index="Alice",
            min_values="auto",
            max_values="auto",
        )

        assert r is not None


def test_peers_set_ranges_and_median(radar_data, monkeypatch):
    comparisons = []
    draw_compare = Radar.draw_radar_compare

    def capture_comparison(self, values, compare_values, **kwargs):
        comparisons.append(compare_values)
        return draw_compare(self, values, compare_values, **kwargs)

    monkeypatch.setattr(Radar, "draw_radar_compare", capture_comparison)
    peers = pl.DataFrame(
        {"goals": [5, 10, 30], "assists": [4, 6, 12], "tackles": [6, 15, 20]}
    )
    result, _, _ = radar.plot_radar(
        radar_data,
        ["goals", "assists", "tackles"],
        "Alice",
        index_compare="median",
        columns_display=["Goals", "Assists", "Tackles"],
        peers=peers,
    )
    assert result.min_range.tolist() == pytest.approx([5.5, 4.2, 6.9])
    assert result.max_range.tolist() == pytest.approx([28, 11.4, 19.5])
    assert comparisons == [(10, 6, 15)]


def test_peer_ranges_support_constant_metrics(radar_data):
    result, _, _ = radar.plot_radar(
        radar_data,
        ["goals", "assists", "tackles"],
        "Alice",
        peers=radar_data.head(1),
    )
    assert (result.min_range < result.max_range).all()


def test_peer_ranges_require_observations(radar_data):
    with pytest.raises(ValueError, match="finite radar limits for goals"):
        radar.plot_radar(
            radar_data,
            ["goals", "assists", "tackles"],
            "Alice",
            peers=radar_data.clear(),
        )

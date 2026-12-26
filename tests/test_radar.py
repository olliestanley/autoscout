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


def test_radar_plots_selected_player_with_default_ranges(radar_data, monkeypatch):
    calls = []
    draw_radar = Radar.draw_radar

    def capture_radar(self, values, **kwargs):
        calls.append(values)
        return draw_radar(self, values, **kwargs)

    monkeypatch.setattr(Radar, "draw_radar", capture_radar)
    result, fig, ax = radar.plot_radar(
        radar_data, ["goals", "assists", "tackles"], index="Alice"
    )

    assert calls == [(15, 6, 15)]
    assert isinstance(result, Radar)
    assert isinstance(fig, mpl.figure.Figure)
    assert isinstance(ax, mpl.axes.Axes)
    assert ax.figure is fig
    assert result.min_range.tolist() == pytest.approx([0.4, 1.4, 11])
    assert result.max_range.tolist() == pytest.approx([14.4, 11.4, 107])


@pytest.mark.parametrize(
    ("comparison", "expected"),
    [("Bob", (12, 9, 20)), ("average", (7.4, 6.2, 44))],
)
def test_radar_draws_comparison_with_custom_labels_and_ranges(
    radar_data, monkeypatch, comparison, expected
):
    calls = []
    draw_compare = Radar.draw_radar_compare

    def capture_comparison(self, values, compare_values, **kwargs):
        calls.append((values, compare_values))
        return draw_compare(self, values, compare_values, **kwargs)

    monkeypatch.setattr(Radar, "draw_radar_compare", capture_comparison)
    labels = ["Goals Scored", "Assists Made", "Tackles Won"]
    result, _, ax = radar.plot_radar(
        radar_data,
        ["goals", "assists", "tackles"],
        index=2,
        index_compare=comparison,
        columns_display=labels,
        lower_is_better=["tackles"],
        min_values=[0, 0, 0],
        max_values=[20, 15, 150],
    )

    ((selected, compared),) = calls
    assert selected == (8, 12, 55)
    assert compared == pytest.approx(expected)
    assert set(labels) <= {label.get_text() for label in ax.texts}
    assert result.min_range.tolist() == [0, 0, 150]
    assert result.max_range.tolist() == [20, 15, 0]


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

import pytest

from autoscout.data.schema import ADDITIVE_STATS, PLAYERS
from autoscout.stats import PLAYER_STATS, STATS, stat_names


def test_registry_covers_numeric_player_columns():
    assert set(PLAYER_STATS) == {
        name for name, dtype in PLAYERS.items() if dtype.is_numeric()
    }
    assert len(ADDITIVE_STATS) == len(set(ADDITIVE_STATS)) == 267
    assert all(stat.name == name and stat.label for name, stat in STATS.items())
    assert STATS["passes_pct"].aggregation == "ratio"
    assert STATS["passes_pct"].unit == "%"


def test_stat_selection():
    passing = stat_names(category="passing", position="CM", per_90=True)
    assert "passes_completed" in passing and "passes_pct" not in passing
    assert "minutes" not in stat_names(per_90=True)
    assert "saves" in stat_names(position="GK")
    assert "saves" not in stat_names(position="ST")
    with pytest.raises(ValueError, match="position"):
        stat_names(position="unknown")
    with pytest.raises(ValueError, match="category"):
        stat_names(category="unknown")

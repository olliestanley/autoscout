"""
Unit tests for autoscout.util module.
"""

import polars as pl
import pytest

from autoscout import util


class TestGetRecord:
    """Tests for util.get_record function."""

    def test_get_record_by_integer_index(self, sample_player_data):
        """Should return single-row DataFrame when given integer index."""
        result = util.get_record(sample_player_data, 0)

        assert isinstance(result, pl.DataFrame)
        assert len(result) == 1
        assert result["player"][0] == "Alice"

    def test_get_record_by_integer_index_middle(self, sample_player_data):
        """Should return correct row for middle index."""
        result = util.get_record(sample_player_data, 3)

        assert isinstance(result, pl.DataFrame)
        assert len(result) == 1
        assert result["player"][0] == "Diana"

    def test_get_record_by_player_name_unique(self, sample_player_data):
        """Should return single-row DataFrame when player name is unique."""
        result = util.get_record(sample_player_data, "Bob")

        assert isinstance(result, pl.DataFrame)
        assert len(result) == 1
        assert result["player"][0] == "Bob"

    def test_get_record_by_player_name_with_duplicates(self):
        """Should return row with highest minutes when multiple matches exist."""
        df = pl.DataFrame(
            {
                "player": ["John", "John", "Jane"],
                "minutes": [90, 180, 270],
                "goals": [1, 3, 2],
            }
        )
        result = util.get_record(df, "John")

        assert isinstance(result, pl.DataFrame)
        assert len(result) == 1
        assert result["minutes"][0] == 180
        assert result["goals"][0] == 3

    def test_get_record_by_team_name_when_no_player_column(self):
        """Should use team column when player column is absent."""
        df = pl.DataFrame(
            {
                "team": ["Team A", "Team B", "Team A"],
                "minutes": [100, 200, 300],
                "goals": [5, 10, 15],
            }
        )
        result = util.get_record(df, "Team A")

        assert isinstance(result, pl.DataFrame)
        assert len(result) == 1
        assert result["minutes"][0] == 300  # highest minutes for Team A


def test_record_namesakes_and_multi_club_keys():
    rows = pl.DataFrame(
        {
            "player": ["A"] * 3,
            "player_id": ["1", "2", "2"],
            "team_id": ["x", "x", "y"],
            "minutes": [5, 12, 30],
        }
    )
    with pytest.raises(ValueError, match="Ambiguous"):
        util.get_record(rows, "A")
    with pytest.raises(ValueError, match="Ambiguous"):
        util.get_record(rows, {"player_id": "2"})
    assert (
        util.get_record(rows, {"player_id": "2", "team_id": "x"})["minutes"].item()
        == 12
    )
    with pytest.raises(ValueError, match="No record"):
        util.get_record(rows, "absent")
    with pytest.raises(ValueError, match="Ambiguous"):
        util.get_record(pl.DataFrame({"team": ["X", "X"]}), "X")

"""
Unit tests for autoscout.util module.
"""

import polars as pl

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

    def test_get_record_returns_dataframe_not_series(self, sample_player_data):
        """Should always return DataFrame, not Series."""
        result_int = util.get_record(sample_player_data, 0)
        result_str = util.get_record(sample_player_data, "Alice")

        assert isinstance(result_int, pl.DataFrame)
        assert isinstance(result_str, pl.DataFrame)

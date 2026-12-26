"""
Unit tests for autoscout.preprocess module.
"""

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from autoscout import preprocess


class TestCombineData:
    """Tests for preprocess.combine_data function."""

    def test_combine_data_basic(self):
        """Should concatenate DataFrames vertically."""
        df1 = pl.DataFrame({"a": [1, 2], "b": [3, 4]})
        df2 = pl.DataFrame({"a": [5, 6], "b": [7, 8]})

        result = preprocess.combine_data([df1, df2])

        assert len(result) == 4
        assert list(result["a"]) == [1, 2, 5, 6]
        assert list(result["b"]) == [3, 4, 7, 8]

    def test_combine_data_inner_join_drops_extra_columns(self):
        """Should drop columns not in all DataFrames with retain_nans=False."""
        df1 = pl.DataFrame({"a": [1, 2], "b": [3, 4]})
        df2 = pl.DataFrame({"a": [5, 6], "c": [7, 8]})

        result = preprocess.combine_data([df1, df2], retain_nans=False)

        assert "a" in result.columns
        assert "b" not in result.columns
        assert "c" not in result.columns

    def test_combine_data_outer_join_retains_all_columns(self):
        """Should retain all columns with retain_nans=True."""
        df1 = pl.DataFrame({"a": [1, 2], "b": [3, 4]})
        df2 = pl.DataFrame({"a": [5, 6], "c": [7, 8]})

        result = preprocess.combine_data([df1, df2], retain_nans=True)

        assert "a" in result.columns
        assert "b" in result.columns
        assert "c" in result.columns
        assert result["b"][2] is None
        assert result["c"][0] is None

    def test_combine_data_multiple_dataframes(self):
        """Should combine more than two DataFrames."""
        dfs = [pl.DataFrame({"a": [i]}) for i in range(5)]

        result = preprocess.combine_data(dfs)

        assert len(result) == 5
        assert list(result["a"]) == [0, 1, 2, 3, 4]

    def test_combine_data_empty_list(self):
        """Should handle empty list gracefully."""
        with pytest.raises(ValueError):
            preprocess.combine_data([])


def test_clamp_by_percentiles_clips_each_selected_column_to_its_own_bounds():
    data = pl.DataFrame(
        {
            "a": [0, 10, 20, 30, 100],
            "b": [1000, 60, 40, 20, -20],
            "other": [0, 10, 20, 30, 100],
        }
    )
    original = data.clone()

    result = preprocess.clamp_by_percentiles(data, ["a", "b"], alpha=0.125)

    assert_frame_equal(
        result,
        pl.DataFrame(
            {
                "a": [5.0, 10.0, 20.0, 30.0, 65.0],
                "b": [530.0, 60.0, 40.0, 20.0, 0.0],
                "other": [0, 10, 20, 30, 100],
            }
        ),
    )
    assert_frame_equal(data, original)


def test_adjust_per_90_scales_selected_columns_and_preserves_input():
    data = pl.DataFrame(
        {"minutes": [90, 180, 45], "goals": [1, 4, 1], "assists": [2, 2, 0]}
    )
    original = data.clone()

    result = preprocess.adjust_per_90(data, ["goals", "assists"])

    assert_frame_equal(
        result,
        pl.DataFrame(
            {
                "minutes": [90, 180, 45],
                "goals": [1.0, 2.0, 2.0],
                "assists": [2.0, 1.0, 0.0],
            }
        ),
    )
    assert_frame_equal(data, original)


class TestFilterCategories:
    """Tests for preprocess.filter_categories function."""

    def test_filter_categories_retain(self):
        """Should keep only specified category columns."""
        df = pl.DataFrame(
            {
                "goals": [1, 2],
                "assists": [3, 4],
                "tackles": [5, 6],
                "interceptions": [7, 8],
            }
        )
        config = {
            "attack": ["goals", "assists"],
            "defense": ["tackles", "interceptions"],
        }

        result = preprocess.filter_categories(df, config, "attack", retain=True)

        assert list(result.columns) == ["goals", "assists"]

    def test_filter_categories_drop(self):
        """Should drop specified category columns when retain=False."""
        df = pl.DataFrame(
            {
                "goals": [1, 2],
                "assists": [3, 4],
                "tackles": [5, 6],
            }
        )
        config = {
            "attack": ["goals", "assists"],
        }

        result = preprocess.filter_categories(df, config, "attack", retain=False)

        assert "goals" not in result.columns
        assert "assists" not in result.columns
        assert "tackles" in result.columns


def test_adjust_defensive_stats_matches_both_keys_and_preserves_counts():
    players = pl.DataFrame(
        {
            "match_id": [2, 1, 1, 1, 3],
            "team_id": [10, 20, 10, 10, 10],
            "tackles_won": [3, 4, 5, 7, 6],
            "interceptions": [1, 2, 0, None, 3],
        }
    )
    possession = pl.DataFrame(
        {
            "match_id": [1, 1, 2],
            "team_id": [10, 20, 10],
            "possession_pct": [70, 30, 50],
        }
    )
    adjusted = preprocess.adjust_defensive_stats(
        players, possession, ["tackles_won", "interceptions"]
    )

    assert adjusted.select(players.columns).equals(players)
    assert adjusted["padj_tackles_won"][:4].to_list() == pytest.approx(
        [3, 0.953623, 8.807971, 12.331159]
    )
    assert adjusted["padj_tackles_won"][4] is None
    assert adjusted["padj_interceptions"].to_list() == pytest.approx(
        [1, 0.476812, 0, None, None]
    )


@pytest.mark.parametrize("missing", [None, float("nan")])
def test_adjust_defensive_stats_propagates_missing_possession(missing):
    players = pl.DataFrame({"match_id": [1], "team_id": [10], "tackles_won": [4]})
    possession = players.select("match_id", "team_id").with_columns(
        possession_pct=pl.lit(missing)
    )
    adjusted = preprocess.adjust_defensive_stats(players, possession, ["tackles_won"])

    assert adjusted["padj_tackles_won"][0] is None


def test_adjust_defensive_stats_rejects_duplicate_team_matches():
    players = pl.DataFrame({"match_id": [1], "team_id": [10], "tackles_won": [4]})
    possession = pl.DataFrame(
        {"match_id": [1, 1], "team_id": [10, 10], "possession_pct": [40, 50]}
    )

    with pytest.raises(pl.exceptions.ComputeError, match="m:1"):
        preprocess.adjust_defensive_stats(players, possession, ["tackles_won"])


def test_adjust_defensive_stats_rejects_out_of_range_possession():
    players = pl.DataFrame({"match_id": [1], "team_id": [10], "tackles_won": [4]})
    possession = players.select("match_id", "team_id").with_columns(
        possession_pct=pl.lit(101)
    )

    with pytest.raises(ValueError, match="between 0 and 100"):
        preprocess.adjust_defensive_stats(players, possession, ["tackles_won"])

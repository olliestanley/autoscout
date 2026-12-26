"""Tests for finding the most similar players."""

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from autoscout import search


@pytest.mark.parametrize("target", ["Target", 2])
def test_search_similar_ranks_by_scaled_euclidean_distance(target):
    data = pl.DataFrame(
        {
            "player": ["Low x", "One axis", "Target", "Balanced", "Maximum"],
            "x": [5, 60, 0, 40, 100],
            "y": [9, 0, 0, 4, 10],
        }
    )
    original = data.clone()

    result = search.search_similar(data, ["x", "y"], target, num=3)

    # After scaling, (0.4, 0.4) is closer than (0.6, 0) by Euclidean distance.
    # Without scaling, (5, 9) is closer than either.
    assert_frame_equal(result, original[[2, 3, 1]])
    assert_frame_equal(data, original)


def test_search_similar_with_num_greater_than_data():
    data = pl.DataFrame({"player": ["Far", "Target", "Near"], "goals": [7, 0, 2]})

    result = search.search_similar(data, ["goals"], "Target", num=100)

    assert_frame_equal(result, data[[1, 2, 0]])

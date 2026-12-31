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


def test_weighted_reference_search_excludes_identity_and_missing_features():
    target = pl.DataFrame(
        {"player_id": ["A"], "position": ["ST"], "x": [0.0], "y": [0.0]}
    )
    pool = pl.DataFrame(
        {
            "player_id": list("ABCDEF"),
            "position": ["ST"] * 5 + ["GK"],
            "x": [0.0, 1.0, 0.0, None, float("inf"), 0.0],
            "y": [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        }
    )
    result = search.search_similar(
        target,
        ["x", "y"],
        {"player_id": "A"},
        reference=pool,
        by="position",
        weights={"x": 4},
        exclude_self=True,
        include_distance=True,
    )
    assert result.select("player_id", "distance").rows() == [("C", 1.0), ("B", 2.0)]


def test_search_empty_ties_and_invalid_inputs():
    data = pl.DataFrame({"player": ["B", "A", "C"], "x": [1.0, 1.0, float("nan")]})
    assert search.search_similar(data, ["x"], "A", exclude_self=True)[
        "player"
    ].to_list() == ["B"]
    assert search.search_similar(data, ["x"], "A", reference=data.clear()).is_empty()
    with pytest.raises(ValueError, match="finite"):
        search.search_similar(data, ["x"], "C")
    for weights in ({"x": -1}, {"x": 0}, {"other": 1}):
        with pytest.raises(ValueError):
            search.search_similar(data, ["x"], 0, weights=weights)

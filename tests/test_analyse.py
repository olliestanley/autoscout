"""
Unit tests for autoscout.analyse module.
"""

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from autoscout import analyse


def test_fit_kmeans_clusters_only_requested_features():
    data = pl.DataFrame(
        {"player": ["A", "B", "C", "D", "E", "F"], "shots": [0, 0, 10, 10, 20, 20]}
    )

    model = analyse.fit_kmeans(data, ["shots"], n_clusters=3)

    assert sorted(model.cluster_centers_.ravel()) == pytest.approx([0, 10, 20])


def test_style_rating_uses_later_configured_metrics():
    data = pl.DataFrame(
        {
            "minutes": [90] * 6,
            "shots": [0, 5, 5, 5, 5, 10],
            "assists": [0, 0, 0, 10, 10, 10],
        }
    )
    original = data.clone()

    result = analyse.estimate_style_ratings(data, {"attack": ["shots", "assists"]})

    scores = result["attack_rating"]
    assert scores.min() == 0
    assert scores.max() == 100
    assert scores[3] > scores[1]
    assert_frame_equal(result.select(original.columns), original)
    assert_frame_equal(data, original)


def test_fitted_style_rating_uses_same_scale_for_single_player_and_batch():
    reference = pl.DataFrame({"minutes": [90, 90, 90], "shots": [0, 5, 10]})
    model = analyse.StyleRatings.fit(reference, {"threat": ["shots"]})
    candidates = pl.DataFrame({"minutes": [180, 90, 90, 90], "shots": [5, 50, 0, 3]})
    result = model.transform(candidates)

    assert_frame_equal(result.select(candidates.columns), candidates)
    assert (
        model.transform(candidates.head(1))["threat_rating"][0]
        == (result["threat_rating"][0])
    )
    assert result["threat_rating"].to_list() == pytest.approx([22.22, 100, 0, 27.78])


def test_fitted_style_ratings_reproduce_reference_ratings(
    large_player_data, sample_rating_config
):
    model = analyse.StyleRatings.fit(large_player_data, sample_rating_config)
    expected = analyse.estimate_style_ratings(large_player_data, sample_rating_config)

    assert_frame_equal(model.transform(large_player_data), expected)
    assert_frame_equal(model.transform(large_player_data.clear()), expected.clear())


@pytest.mark.parametrize(
    ("candidate", "error"),
    [
        ({"minutes": [0], "shots": [4]}, "positive, finite minutes"),
        ({"minutes": [90], "shots": [None]}, "finite values"),
    ],
)
def test_fitted_style_ratings_reject_invalid_candidate_stats(candidate, error):
    reference = pl.DataFrame({"minutes": [90, 90], "shots": [1, 5]})
    model = analyse.StyleRatings.fit(reference, {"threat": ["shots"]})

    with pytest.raises(ValueError, match=error):
        model.transform(pl.DataFrame(candidate))

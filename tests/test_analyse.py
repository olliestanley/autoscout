"""
Unit tests for autoscout.analyse module.
"""

from polars.testing import assert_frame_equal
from sklearn.cluster import KMeans

from autoscout import analyse


class TestEstimateStyleRatings:
    """Tests for analyse.estimate_style_ratings function."""

    def test_estimate_style_ratings_creates_rating_columns(
        self, large_player_data, sample_rating_config
    ):
        """Should create rating columns based on config."""
        result = analyse.estimate_style_ratings(large_player_data, sample_rating_config)

        assert "attack_rating" in result.columns
        assert "defense_rating" in result.columns

    def test_estimate_style_ratings_range(
        self, large_player_data, sample_rating_config
    ):
        """Ratings should be in 0-100 range."""
        result = analyse.estimate_style_ratings(large_player_data, sample_rating_config)

        assert result["attack_rating"].min() >= 0
        assert result["attack_rating"].max() <= 100
        assert result["defense_rating"].min() >= 0
        assert result["defense_rating"].max() <= 100

    def test_estimate_style_ratings_preserves_original_stats(
        self, large_player_data, sample_rating_config
    ):
        result = analyse.estimate_style_ratings(large_player_data, sample_rating_config)

        assert_frame_equal(result.select(large_player_data.columns), large_player_data)

    def test_estimate_style_ratings_does_not_modify_original(
        self, large_player_data, sample_rating_config
    ):
        """Should not modify original DataFrame."""
        original_shape = large_player_data.shape

        analyse.estimate_style_ratings(large_player_data, sample_rating_config)

        assert large_player_data.shape == original_shape
        assert "attack_rating" not in large_player_data.columns


class TestFitKmeans:
    """Tests for analyse.fit_kmeans function."""

    def test_fit_kmeans_returns_kmeans_estimator(self, large_player_data):
        """Should return KMeans estimator."""
        result = analyse.fit_kmeans(
            large_player_data,
            ["goals", "assists", "shots"],
            n_clusters=3,
        )

        assert isinstance(result, KMeans)

    def test_fit_kmeans_correct_clusters(self, large_player_data):
        """Should have correct number of clusters."""
        result = analyse.fit_kmeans(
            large_player_data,
            ["goals", "assists", "shots"],
            n_clusters=5,
        )

        assert result.n_clusters == 5

    def test_fit_kmeans_is_fitted(self, large_player_data):
        """Returned KMeans should be fitted."""
        result = analyse.fit_kmeans(
            large_player_data,
            ["goals", "assists", "shots"],
            n_clusters=3,
        )

        # Fitted KMeans has cluster_centers_ attribute
        assert hasattr(result, "cluster_centers_")
        assert result.cluster_centers_ is not None

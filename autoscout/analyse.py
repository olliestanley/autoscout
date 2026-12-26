"""Estimate player style ratings and fit clusters."""

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import chain
from typing import Self

import numpy as np
import polars as pl
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler

from autoscout.preprocess import adjust_per_90


@dataclass(frozen=True)
class _StyleRating:
    indices: list[int]
    component: PCA
    score_scale: MinMaxScaler


@dataclass(frozen=True)
class StyleRatings:
    """Style ratings calibrated to one reference cohort."""

    _features: tuple[str, ...]
    _lower: np.ndarray
    _upper: np.ndarray
    _feature_scale: MinMaxScaler
    _ratings: dict[str, _StyleRating]

    @classmethod
    def fit(cls, reference: pl.DataFrame, config: dict[str, Sequence[str]]) -> Self:
        """Fit 5th–95th percentile bounds, feature scaling, and one PCA per rating."""
        if not config or any(not columns for columns in config.values()):
            raise ValueError(
                "Define at least one rating with features for every rating"
            )
        if reference.height < 2:
            raise ValueError("Style ratings need at least two reference players")

        features = tuple(dict.fromkeys(chain.from_iterable(config.values())))
        rates = _per_90_features(reference, features)
        lower, upper = np.quantile(rates, [0.05, 0.95], axis=0)
        feature_scale = MinMaxScaler()
        scaled = feature_scale.fit_transform(np.clip(rates, lower, upper))

        feature_index = {column: index for index, column in enumerate(features)}
        ratings = {}
        for name, columns in config.items():
            indices = [feature_index[column] for column in columns]
            component = PCA(n_components=1).fit(scaled[:, indices])
            scores = component.transform(scaled[:, indices])
            ratings[name] = _StyleRating(
                indices, component, MinMaxScaler(clip=True).fit(scores)
            )
        return cls(features, lower, upper, feature_scale, ratings)

    def transform(self, data: pl.DataFrame) -> pl.DataFrame:
        """Append 0–100 ratings using the fitted cohort and preserve the input stats."""
        rates = _per_90_features(data, self._features)
        if data.is_empty():
            return data.with_columns(
                pl.Series(f"{name}_rating", [], dtype=pl.Float64)
                for name in self._ratings
            )

        scaled = self._feature_scale.transform(np.clip(rates, self._lower, self._upper))
        ratings = []
        for name, rating in self._ratings.items():
            scores = rating.component.transform(scaled[:, rating.indices])
            values = rating.score_scale.transform(scores).ravel()
            ratings.append(pl.Series(f"{name}_rating", (100 * values).round(2)))
        return data.with_columns(ratings)


def _per_90_features(data: pl.DataFrame, features: Sequence[str]) -> np.ndarray:
    """Prepare features with the same units for fitting and scoring."""
    minutes = data["minutes"].cast(pl.Float64).to_numpy()
    if not np.all(np.isfinite(minutes) & (minutes > 0)):
        raise ValueError("Style ratings require positive, finite minutes")
    rates = adjust_per_90(data, features).select(features).to_numpy()
    if not np.isfinite(rates).all():
        raise ValueError("Style ratings require finite values for all configured stats")
    return rates


def estimate_style_ratings(
    data: pl.DataFrame,
    config: dict[str, Sequence[str]],
) -> pl.DataFrame:
    """Fit and append cohort-relative style ratings for the same data."""
    if not config:
        return data
    return StyleRatings.fit(data, config).transform(data)


def fit_kmeans(data: pl.DataFrame, columns: Sequence[str], n_clusters: int) -> KMeans:
    """Fit KMeans with the given cluster count and caller-prepared features."""
    return KMeans(n_clusters=n_clusters).fit(data.select(columns))

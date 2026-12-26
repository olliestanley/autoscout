"""Estimate player style ratings and fit clusters."""

from collections.abc import Sequence
from itertools import chain

import polars as pl
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import minmax_scale

from autoscout.preprocess import adjust_per_90, clamp_by_percentiles


def estimate_style_ratings(
    data: pl.DataFrame,
    config: dict[str, Sequence[str]],
) -> pl.DataFrame:
    """Append cohort-relative style ratings in the range 0–100.

    Adjust features per 90 minutes, clamp outliers, and scale the features once.
    Each rating uses the first principal component of its configured features.
    """
    if not config:
        return data

    features = list(dict.fromkeys(chain.from_iterable(config.values())))
    rates = adjust_per_90(data, features).select(features)
    clamped = clamp_by_percentiles(rates, features)
    scaled = pl.DataFrame(
        minmax_scale(clamped.to_numpy()), schema=features, orient="row"
    )

    ratings = []
    for name, columns in config.items():
        scores = PCA(n_components=1).fit_transform(scaled.select(columns)).ravel()
        ratings.append(
            pl.Series(f"{name}_rating", (100 * minmax_scale(scores)).round(2))
        )
    return data.with_columns(ratings)


def fit_kmeans(data: pl.DataFrame, columns: Sequence[str], n_clusters: int) -> KMeans:
    """Fit KMeans with the given cluster count and caller-prepared features."""
    return KMeans(n_clusters=n_clusters).fit(data.select(columns))

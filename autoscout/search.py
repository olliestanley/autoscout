from collections.abc import Sequence

import numpy as np
import polars as pl
from scipy.spatial import distance
from sklearn.preprocessing import MinMaxScaler

from autoscout.util import get_record


def search_similar(
    data: pl.DataFrame, columns: Sequence[str], index: str | int, num: int = 5
) -> pl.DataFrame:
    """
    Search `data` for `num` records which are most similar to the record at the given
    `index`, using `columns` as data points to assess similarity of. This may allow
    identifying players or teams with similar profiles.

    Similarity is assessed by Euclidean distance. Values are min-max scaled to reduce
    bias however they are not adjusted per-90 minutes. To achieve this, it is advised
    to use `autoscout.preprocess.adjust_per_90` first.

    Args:
        data: DataFrame to search within.
        columns: Sequence of column names in `data` which contain values to assess for
            similarity across rows.
        index: Index of the baseline row which is to be used to assess similarity
            against. See `autoscout.util.get_record()` for how this is interpreted.
        num: Number of most similar rows to output. Defaults to 5.

    Returns:
        DataFrame, containing `num` rows from `data` which are most similar to the row
        acquired by `index`.
    """

    scaler = MinMaxScaler()
    baseline = get_record(data, index).select(columns)
    scaled = scaler.fit_transform(data.select(columns))
    baseline_scaled = scaler.transform(baseline)
    distances = distance.cdist(scaled, baseline_scaled).ravel()
    indices = np.argsort(distances, kind="stable")[:num]
    return data[indices]

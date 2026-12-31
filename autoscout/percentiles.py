"""Cohort-relative midrank percentiles for already comparable values."""

from collections.abc import Sequence
from math import isfinite

import numpy as np
import polars as pl


def percentiles(
    data: pl.DataFrame,
    columns: Sequence[str],
    *,
    reference: pl.DataFrame | None = None,
    by: str | Sequence[str] = (),
    min_minutes: float = 0,
    exclude_by: str | Sequence[str] = (),
    include_counts: bool = False,
) -> pl.DataFrame:
    """Append <stat>_percentile (0–100) and optionally <stat>_peers.

    Compare within each group in `by`. Only the reference pool is filtered
    by minutes. Without a reference each row excludes itself. With a separate
    reference all rows are eligible unless exclude_by identifies a matching
    record (e.g. player_id or a player/club key unique within each pool).

    Each peer below the value contributes one point, ties half a point.
    Non-finite peers are omitted per metric. Missing groups, missing target
    values and empty pools give null ranks. Higher always means more.
    """
    if not columns or isinstance(columns, str) or len(set(columns)) != len(columns):
        raise ValueError("Specify distinct metric columns")
    if not isfinite(min_minutes) or min_minutes < 0:
        raise ValueError("min_minutes must be finite and non-negative")
    groups = [by] if isinstance(by, str) else list(by)
    keys = [exclude_by] if isinstance(exclude_by, str) else list(exclude_by)
    pool = data if reference is None else reference
    if min_minutes:
        minutes = pl.col("minutes").cast(pl.Float64)
        eligible = (minutes.is_finite() & (minutes >= min_minutes)).fill_null(False)
        mask = pool.select(eligible).to_series().to_numpy()
    else:
        mask = np.ones(pool.height, dtype=bool)

    def indices(frame: pl.DataFrame) -> dict[tuple, list[int]]:
        if not groups:
            return {(): list(range(frame.height))}
        parts: dict[tuple, list[int]] = {}
        for i, key in enumerate(frame.select(groups).iter_rows()):
            if None not in key:
                parts.setdefault(key, []).append(i)
        return parts

    targets = data.select(pl.col(columns).cast(pl.Float64)).to_numpy()
    values = (
        targets
        if reference is None
        else pool.select(pl.col(columns).cast(pl.Float64)).to_numpy()
    )
    target_keys = data.select(keys).rows() if keys else []
    pool_keys = pool.select(keys).rows() if keys else []
    ranks = np.full(targets.shape, np.nan)
    counts = np.zeros(targets.shape, dtype=np.uint32)
    pools = indices(pool)
    for group, rows in indices(data).items():
        peers = [i for i in pools.get(group, []) if mask[i]]
        if not peers:
            continue
        if keys:
            lookup = {pool_keys[i]: i for i in peers}
            if len(lookup) != len(peers) or any(None in key for key in lookup):
                raise ValueError(
                    "exclude_by needs unique, non-null peer keys per group"
                )
            excluded = [lookup.get(target_keys[i], -1) for i in rows]
        elif reference is None:
            excluded = [i if mask[i] else -1 for i in rows]
        else:
            excluded = [-1] * len(rows)
        own = values[excluded].copy()
        own[np.array(excluded) == -1] = np.nan
        for j in range(len(columns)):
            sample = values[peers, j]
            ordered = np.sort(sample[np.isfinite(sample)])
            x = targets[rows, j]
            omit = np.isfinite(own[:, j])
            n = ordered.size - omit.astype(int)
            # Sum of strict and inclusive ranks gives twice the midrank.
            score = np.searchsorted(ordered, x) + np.searchsorted(
                ordered, x, side="right"
            )
            score -= omit & (own[:, j] < x)
            score -= omit & (own[:, j] <= x)
            counts[rows, j] = n
            ranks[rows, j] = np.where(
                (n > 0) & np.isfinite(x), 50 * score / np.maximum(n, 1), np.nan
            )
    output = []
    for j, name in enumerate(columns):
        output.append(pl.Series(f"{name}_percentile", ranks[:, j], nan_to_null=True))
        if include_counts:
            output.append(pl.Series(f"{name}_peers", counts[:, j]))
    if any(s.name in data.columns for s in output):
        raise ValueError("Percentile output columns already exist")
    return data.with_columns(output)

"""Weighted similarity on comparable features."""

from collections.abc import Mapping, Sequence

import numpy as np
import polars as pl

from autoscout.util import Record, get_record


def search_similar(
    data: pl.DataFrame,
    columns: Sequence[str],
    index: Record,
    num: int = 5,
    *,
    reference: pl.DataFrame | None = None,
    by: str | Sequence[str] = (),
    weights: Mapping[str, float] | None = None,
    exclude_self: bool = False,
    include_distance: bool = False,
) -> pl.DataFrame:
    """Find nearest rows in the reference pool (defaults to data).

    Prepare rates before searching. Match optional group columns to the target.
    Fit min-max ranges on complete candidates before excluding the target.
    Constant features add no distance. Weights multiply squared differences
    and default to one. Input order breaks ties. Non-finite targets raise.

    With exclude_self, omit the same player across clubs (or the same team
    for team tables). Without IDs, exclusion works by row within data only.
    """
    if (
        num < 0
        or not columns
        or isinstance(columns, str)
        or len(set(columns)) != len(columns)
    ):
        raise ValueError("Specify distinct features and a non-negative result count")
    weights = weights or {}
    if set(weights).difference(columns):
        raise ValueError("Unknown feature in weights")
    w = np.array([weights.get(name, 1.0) for name in columns], dtype=float)
    if not np.isfinite(w).all() or (w < 0).any() or not w.any():
        raise ValueError(
            "Use finite non-negative weights with at least one positive value"
        )
    features = [name for name, weight in zip(columns, w, strict=True) if weight > 0]
    pool = data if reference is None else reference
    target = get_record(data, index)
    values = pl.col(features).cast(pl.Float64)
    point = target.select(values).to_numpy()[0]
    if not np.isfinite(point).all():
        raise ValueError("Target features must be finite")
    if include_distance and "distance" in pool.columns:
        raise ValueError("Output distance column already exists")

    eligible = pl.all_horizontal(values.is_finite())
    for key in [by] if isinstance(by, str) else by:
        if target[key][0] is None:
            raise ValueError(f"Missing target group: {key}")
        eligible &= pl.col(key) == target[key][0]
    keep = pool.select(eligible.fill_null(False)).to_series().to_numpy()
    candidates = pool.filter(keep)
    allowed = np.ones(candidates.height, dtype=bool)
    if exclude_self:
        identity = (
            "player_id"
            if "player_id" in data.columns or "player" in data.columns
            else "team_id"
        )
        if (
            identity in data.columns
            and identity in pool.columns
            and target[identity][0] is not None
        ):
            allowed = (
                (candidates[identity] != target[identity][0]).fill_null(True).to_numpy()
            )
        elif pool is data:
            row = get_record(data.with_row_index("__row"), index)["__row"][0]
            allowed = np.flatnonzero(keep) != row
        else:
            raise ValueError("Self exclusion across tables requires a shared ID column")
    distances = np.empty(candidates.height)
    if candidates.height:
        matrix = candidates.select(values).to_numpy()
        span = np.ptp(matrix, axis=0)
        delta = np.divide(
            matrix - point, span, out=np.zeros_like(matrix), where=span > 0
        )
        distances = np.sqrt((delta**2) @ w[w > 0])
    order = np.argsort(distances, kind="stable")
    if include_distance:
        candidates = candidates.with_columns(distance=pl.Series(distances))
    return candidates[order[allowed[order]][:num]]

"""Record selection for profiles, search and visualisation."""

from collections.abc import Mapping

import polars as pl

type Record = int | str | Mapping[str, str | int]


def get_record(data: pl.DataFrame, index: Record) -> pl.DataFrame:
    """Resolve a row number, display name or exact key mapping to one row.

    Use {"player_id": ..., "team_id": ...} for multi-club players. Names
    prefer the unique longest appearance when identity is unambiguous.
    Exact keys must always identify one row.
    """
    if isinstance(index, int):
        return data[index]
    if isinstance(index, str):
        column = "player" if "player" in data.columns else "team"
        matches = data.filter(pl.col(column) == index)
        identity = f"{column}_id"
        if (
            matches.height > 1
            and identity in matches.columns
            and matches[identity].n_unique() > 1
        ):
            raise ValueError(
                f"Ambiguous {column} name {index!r}. Select by {identity}."
            )
        if matches.height > 1 and "minutes" in matches.columns:
            minutes = pl.col("minutes").cast(pl.Float64).fill_nan(None)
            if matches.select(minutes.is_not_null().any()).item():
                matches = matches.filter(minutes == minutes.max())
    else:
        if not index:
            raise ValueError("Specify a non-empty record key")
        matches = data.filter(*(pl.col(k) == v for k, v in index.items()))
    if matches.is_empty():
        raise ValueError(f"No record matches {index!r}")
    if matches.height != 1:
        raise ValueError(f"Ambiguous record {index!r}. Specify additional key columns.")
    return matches

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import polars as pl
from sklearn.preprocessing import minmax_scale


def get_record(data: pl.DataFrame, index: str | int) -> pl.DataFrame:
    """
    Get a single row from the given DataFrame, based on a contextually interpreted
    `index` value.

    Args:
        data: Initial DataFrame to get a row from.
        index: Identifier for the row. If `index` is of type `int`, it will be used as
            a row index, so the result will be `data[index]`. If `index` is of
            type `str` it will be used to obtain a row by matching `index` to a player
            or team name column. If both a player and team column are present, player
            is preferred. If there are multiple matches, the row with the greatest
            value of the `minutes` column is preferred.

    Returns:
        DataFrame containing a single row from the input DataFrame.
    """

    if isinstance(index, int):
        return data[index]

    name_column = "player" if "player" in data.columns else "team"
    matches = data.filter(pl.col(name_column) == index)
    if matches.height > 1:
        return matches.sort(
            "minutes", descending=True, nulls_last=True, maintain_order=True
        ).head(1)
    return matches


def min_max_scale(
    data: pl.DataFrame, columns: Sequence[str], inplace: bool = False
) -> pl.DataFrame:
    """
    Scale selected `columns` in `data` to [0, 1].

    Args:
        data: Original data to scale.
        columns: Columns to perform scaling on.
        inplace: Modify existing DataFrame. Not recommended.

    Returns:
        DataFrame with selected columns scaled.
    """

    scaled = minmax_scale(data.select(columns).to_numpy())
    values = pl.DataFrame(scaled, schema=list(columns), orient="row")
    if inplace:
        for column in columns:
            data.replace_column(data.get_column_index(column), values[column])
        return data
    return data.with_columns(values)


def load_json(
    file_path: str | Path,
) -> dict[str, Any]:
    """
    Load `file_path` from JSON to dict.
    """

    file_path = Path(file_path)

    with open(file_path) as f:
        loaded_json: dict[str, Any] = json.load(f)

    return loaded_json


def load_csv(file_path: str | Path, **kwargs) -> pl.DataFrame:
    """Load a CSV file. Keyword arguments are passed to Polars."""
    return pl.read_csv(file_path, **kwargs)


def write_csv(
    df: pl.DataFrame,
    out_dir: str | Path,
    basename: str,
    **kwargs,
) -> Path:
    """
    Write `df` to a file named `basename`.csv in directory `out_dir`.

    Args:
        df: DataFrame to write.
        out_dir: Directory to write in.
        basename: Stem for the file name to write to.
        **kwargs: Passed to `DataFrame.write_csv()`.

    Returns:
        Path to the written CSV.
    """

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{basename}.csv"
    df.write_csv(out_path, **kwargs)
    return out_path

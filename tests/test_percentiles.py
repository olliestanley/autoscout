import polars as pl
import pytest

from autoscout.percentiles import percentiles


def test_grouped_ties_missing_and_minutes():
    rows = pl.DataFrame(
        {
            "role": ["CB", "GK", "CB", "CB", "CB", None],
            "minutes": [90, 90, 90, 90, 5, 90],
            "a": [1.0, 2.0, 1.0, 2.0, 1.5, 5.0],
            "b": [None, 1.0, 3.0, float("nan"), float("inf"), 1.0],
        }
    )
    result = percentiles(
        rows, ["a", "b"], by="role", min_minutes=45, include_counts=True
    )
    assert result.select(rows.columns).equals(rows)
    assert result["a_percentile"].to_list() == [
        25.0,
        None,
        25.0,
        100.0,
        pytest.approx(200 / 3),
        None,
    ]
    assert result["a_peers"].to_list() == [2, 0, 2, 2, 3, 0]
    assert result["b_percentile"].null_count() == 6
    assert result["b_peers"].to_list() == [1, 0, 0, 1, 1, 0]


def test_external_reference_can_exclude_a_different_value_for_same_id():
    pool = pl.DataFrame({"id": ["x", "y", "z"], "stat": [0, 1, 2]})
    data = pl.DataFrame({"id": ["x", "y", "a"], "stat": [1, 0, 3]})
    result = percentiles(
        data, ["stat"], reference=pool, exclude_by="id", include_counts=True
    )
    assert result["stat_percentile"].to_list() == [25, 25, 100]
    assert result["stat_peers"].to_list() == [2, 2, 3]
    assert percentiles(data, ["stat"], reference=pool)["stat_percentile"][0] == 50
    with pytest.raises(ValueError, match="unique"):
        percentiles(data, ["stat"], reference=pl.concat([pool, pool]), exclude_by="id")


def test_empty_and_invalid():
    data = pl.DataFrame({"x": [1, 2]})
    assert (
        percentiles(data, ["x"], reference=data.clear())["x_percentile"].null_count()
        == 2
    )
    assert percentiles(data.clear(), ["x"]).is_empty()
    with pytest.raises(ValueError, match="min_minutes"):
        percentiles(data, ["x"], min_minutes=-1)
    with pytest.raises(ValueError, match="already exist"):
        percentiles(percentiles(data, ["x"]), ["x"])

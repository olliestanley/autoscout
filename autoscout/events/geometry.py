"""Polars expressions for 0–100 coordinates attacking towards (100, 50).

Distances are metres and angles are radians. Coordinates are never clipped.
"""

from dataclasses import dataclass
from math import isfinite

import polars as pl


@dataclass(frozen=True)
class Pitch:
    """Pitch dimensions in metres, including the width between the posts."""

    length: float = 105.0
    width: float = 68.0
    goal_width: float = 7.32

    def __post_init__(self) -> None:
        if not all(
            isfinite(v) and v > 0 for v in (self.length, self.width, self.goal_width)
        ):
            raise ValueError("Pitch dimensions must be finite and positive")
        if self.goal_width >= self.width:
            raise ValueError("Goal must be narrower than the pitch")


DEFAULT_PITCH = Pitch()
Column = str | pl.Expr


def _coord(value: Column) -> pl.Expr:
    expr = pl.col(value) if isinstance(value, str) else value
    return expr.cast(pl.Float64).fill_nan(None)


def rotate(x: Column = "x", y: Column = "y") -> tuple[pl.Expr, pl.Expr]:
    """Rotate a location by 180 degrees to switch team perspectives."""
    return (100 - _coord(x)).alias("x"), (100 - _coord(y)).alias("y")


def to_metres(
    x: Column = "x", y: Column = "y", *, pitch: Pitch = DEFAULT_PITCH
) -> tuple[pl.Expr, pl.Expr]:
    """Return longitudinal and lateral distances from the (0, 0) corner."""
    return _coord(x) * pitch.length / 100, _coord(y) * pitch.width / 100


def _goal_offsets(x: Column, y: Column, pitch: Pitch) -> tuple[pl.Expr, pl.Expr]:
    return to_metres(100 - _coord(x), _coord(y) - 50, pitch=pitch)


def distance_to_goal(
    x: Column = "x", y: Column = "y", *, pitch: Pitch = DEFAULT_PITCH
) -> pl.Expr:
    """Straight-line distance to the centre of the attacking goal."""
    dx, dy = _goal_offsets(x, y, pitch)
    return (dx**2 + dy**2).sqrt()


def goal_angle(
    x: Column = "x", y: Column = "y", *, pitch: Pitch = DEFAULT_PITCH
) -> pl.Expr:
    """Angle between the vectors to the posts in [0, pi], undefined at a post."""
    dx, dy = _goal_offsets(x, y, pitch)
    # atan2 of the absolute cross product and dot product retains obtuse angles.
    cross = pitch.goal_width * dx.abs()
    dot = dx**2 + dy**2 - (pitch.goal_width / 2) ** 2
    at_post = (dx == 0) & (dot.abs() < 1e-12)
    return pl.when(~at_post).then(pl.arctan2(cross, dot))


def _displacement(pitch: Pitch) -> tuple[pl.Expr, pl.Expr]:
    return to_metres(
        _coord("end_x") - _coord("x"), _coord("end_y") - _coord("y"), pitch=pitch
    )


def action_length(*, pitch: Pitch = DEFAULT_PITCH) -> pl.Expr:
    """Distance between the start and end of an action."""
    dx, dy = _displacement(pitch)
    return (dx**2 + dy**2).sqrt()


def action_angle(*, pitch: Pitch = DEFAULT_PITCH) -> pl.Expr:
    """Signed direction from +x towards +y, null for a stationary action."""
    dx, dy = _displacement(pitch)
    return pl.when((dx != 0) | (dy != 0)).then(pl.arctan2(dy, dx))


def progression(*, pitch: Pitch = DEFAULT_PITCH) -> pl.Expr:
    """Reduction in distance to goal, negative when moving away."""
    return distance_to_goal(pitch=pitch) - distance_to_goal(
        "end_x", "end_y", pitch=pitch
    )


def in_penalty_area(
    x: Column = "x", y: Column = "y", *, pitch: Pitch = DEFAULT_PITCH
) -> pl.Expr:
    """Whether a location lies inside the attacking penalty area, lines included."""
    dx, dy = _goal_offsets(x, y, pitch)
    return pl.when(dx.is_not_null() & dy.is_not_null()).then(
        dx.is_between(0, 16.5 + 1e-12)
        & (dy.abs() <= 16.5 + pitch.goal_width / 2 + 1e-12)
    )


def enters_penalty_area(*, pitch: Pitch = DEFAULT_PITCH) -> pl.Expr:
    """Whether an action goes from outside to inside, null for missing locations."""
    start = in_penalty_area(pitch=pitch)
    end = in_penalty_area("end_x", "end_y", pitch=pitch)
    return pl.when(start.is_not_null() & end.is_not_null()).then(~start & end)

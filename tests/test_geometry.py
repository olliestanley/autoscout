import math

import polars as pl
import pytest

from autoscout.events import geometry as geo


def test_goal_opening_is_symmetric_and_handles_the_goal_line():
    post = 50 + 100 * 3.66 / 68
    shots = pl.LazyFrame(
        {"x": [90, 90, 90, 100, 100, 100], "y": [50.0, 40.0, 60.0, 50.0, post, 65.0]}
    )
    result = shots.select(
        distance=geo.distance_to_goal(), angle=geo.goal_angle()
    ).collect()
    assert result["distance"][0] == pytest.approx(10.5)
    assert result["angle"][0] == pytest.approx(2 * math.atan(3.66 / 10.5))
    assert result["angle"][1] == result["angle"][2] < result["angle"][0]
    assert result["angle"].to_list()[3:] == [math.pi, None, 0.0]


def test_action_geometry_respects_pitch_scale_and_direction():
    pitch = geo.Pitch(length=100, width=80)
    actions = pl.DataFrame(
        {"x": [80, 83], "y": [50, 55], "end_x": [83, 80], "end_y": [55, 50]}
    )
    assert actions.select(*geo.to_metres(*geo.rotate(), pitch=pitch)).row(0) == (
        20.0,
        40.0,
    )
    result = actions.select(
        length=geo.action_length(pitch=pitch),
        angle=geo.action_angle(pitch=pitch),
        progression=geo.progression(pitch=pitch),
    )
    assert result["length"].to_list() == [5.0, 5.0]
    assert result["angle"].to_list() == pytest.approx(
        [math.atan2(4, 3), math.atan2(-4, -3)]
    )
    gain = 20 - math.hypot(17, 4)
    assert result["progression"].to_list() == pytest.approx([gain, -gain])


def test_entry_requires_known_endpoints_and_includes_the_box_line():
    pitch = geo.Pitch(length=100)
    actions = pl.DataFrame(
        {
            "x": [70.0, 90.0, 90.0, 70.0, 70.0],
            "y": [50.0] * 5,
            "end_x": [83.5, 90.0, None, 101.0, float("nan")],
            "end_y": [50.0] * 5,
        }
    )
    result = actions.select(
        entry=geo.enters_penalty_area(pitch=pitch), angle=geo.action_angle()
    )
    assert result["entry"].to_list() == [True, False, None, False, None]
    assert result["angle"].to_list() == [0.0, None, None, 0.0, None]

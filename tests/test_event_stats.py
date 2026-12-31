import polars as pl
import pytest

from autoscout import events
from autoscout.data import opta
from autoscout.data.schema import EVENTS, PLAYER_MATCH_KEY
from autoscout.stats import EVENT_STATS, PLAYER_STATS, stat_names


def action(i, kind, player, **kwargs):
    return (
        dict(
            match_id="match",
            event_id=str(i),
            event_index=i,
            period=1,
            minute=1,
            second=i,
            team_id="club",
            player_id=player,
            event_type=kind,
            outcome=True,
            x=50.0,
            y=50.0,
            is_cross=False,
            is_throw_in=False,
            is_goal_kick=False,
            qualifier_json="{}",
        )
        | kwargs
    )


def table(*rows):
    return pl.DataFrame(list(rows), schema=EVENTS)


def test_linked_pass_shot_and_carry():
    raw = table(
        action(1, "pass", "p", end_x=75.0, end_y=50.0),
        action(
            2,
            "shot",
            "q",
            x=90.0,
            situation="OpenPlay",
            is_goal=True,
            provider_xg=0.35,
            provider_xgot=0.7,
            qualifier_json='{"29":null}',
        ),
    )
    totals = events.player_stats(opta.with_link_context(raw.reverse()))
    assert totals.columns == [*PLAYER_MATCH_KEY, *EVENT_STATS]
    assert not set(PLAYER_STATS).intersection(EVENT_STATS)
    assert stat_names(source="event") == list(EVENT_STATS)
    p, q = totals.to_dicts()
    assert (
        p["progressive_passes"]
        == p["passes_into_final_third"]
        == p["medium_passes_completed"]
        == 1
    )
    assert p["pass_distance"] == p["forward_pass_distance"] == 26.25
    assert p["sca"] == p["gca_live_pass"] == p["assisted_shots"] == 1
    assert p["xag"] == 0.35 and q["xgot"] == 0.7
    assert q["passes_received"] == q["progressive_passes_received"] == 1
    assert q["inferred_carries"] == q["carries_into_box"] == 1
    assert q["carry_distance"] == pytest.approx(15.75)
    assert q["non_penalty_shot_distance"] == pytest.approx(10.5)
    assert events.player_stats(raw)["xag"].null_count() == 2
    assert events.player_stats(raw.clear()).schema == totals.schema


def test_restarts_failed_passes_and_short_box_entries():
    raw = table(
        action(1, "pass", "a", x=82.0, end_x=85.0, end_y=50.0, is_cross=True),
        action(
            2, "pass", "a", x=40.0, end_x=90.0, end_y=50.0, qualifier_json='{"6":null}'
        ),
        action(3, "pass", "a", x=40.0, end_x=90.0, end_y=50.0, outcome=False),
        action(4, "offside_pass", "a"),
    )
    p = events.player_stats(opta.with_link_context(raw)).row(0, named=True)
    assert p["event_passes"] == 3 and p["event_passes_completed"] == 2
    assert p["progressive_passes"] == p["passes_into_box"] == p["crosses_into_box"] == 1
    assert p["passes_into_final_third"] == 0
    assert p["dead_passes"] == p["offside_passes"] == 1
    assert p["long_passes"] == 2 and p["long_passes_completed"] == 1


def test_missing_measurements_penalties_and_own_goals():
    raw = table(
        action(1, "pass", "a", end_x=None, end_y=50.0),
        action(2, "shot", "b", situation="Penalty", qualifier_json='{"29":null}'),
        action(3, "shot", "b", situation="OpenPlay", is_own_goal=True),
    )
    a, b = events.player_stats(opta.with_link_context(raw)).to_dicts()
    assert a["pass_distance"] is None and a["xag"] is None
    assert a["event_passes"] == 1 and a["xgot"] == 0
    assert b["non_penalty_shots"] == 0 and b["xgot"] is None
    assert b["carry_distance"] is None


def test_tackles_both_perspectives_and_match_boundaries():
    raw = table(
        action(1, "take_on", "a", x=75.0, outcome=False),
        action(2, "tackle", "b", x=25.0, team_id="away"),
        action(1, "tackle", "b", x=80.0, team_id="away", match_id="other"),
    )
    result = events.player_stats(raw)
    assert result["take_ons_tackled"].sum() == result["dribblers_tackled"].sum() == 1
    assert (
        result["tackles_defensive_third"].sum()
        == result["tackles_attacking_third"].sum()
        == 1
    )

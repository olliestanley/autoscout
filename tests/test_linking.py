import polars as pl
import pytest

from autoscout import events
from autoscout.data import opta
from autoscout.data.schema import EVENTS


def event(i, kind, player, **kwargs):
    return (
        dict(
            match_id="m",
            event_id=f"id-{i}",
            event_index=i,
            period=1,
            minute=0,
            second=i,
            team_id="t",
            player_id=player,
            event_type=kind,
            outcome=True,
            qualifier_json="{}",
            x=30.0,
            y=40.0,
        )
        | kwargs
    )


def stream(*rows):
    return pl.DataFrame(list(rows), schema=EVENTS)


def test_links_preserve_keys_and_distinguish_shot_assist_from_creation():
    data = stream(
        event(1, "pass", "a"),
        event(2, "pass", "b"),
        event(3, "take_on", "c"),
        event(4, "shot", "c", qualifier_json='{"29": null}', is_goal=True),
        event(5, "shot", "d"),
    )
    links = events.link_actions(opta.with_link_context(data.reverse()))
    assert links.select("source_event_id", "target_event_id", "link_type").rows() == [
        ("id-1", "id-2", "reception"),
        ("id-2", "id-3", "reception"),
        ("id-3", "id-4", "continuation"),
        ("id-2", "id-4", "shot_assist"),
        ("id-2", "id-4", "creation"),
        ("id-3", "id-4", "creation"),
    ]
    assert "shot_assist" not in events.link_actions(data)["link_type"]
    assert events.link_actions(data.clear()).schema == links.schema


@pytest.mark.parametrize(
    "change",
    [
        {"match_id": "other"},
        {"period": 2},
        {"second": 30},
        {"second": 0},
        {"team_id": "opponent"},
        {"player_id": None},
    ],
)
def test_no_links_across_boundaries(change):
    shot = event(2, "shot", "b", qualifier_json='{"29":null}') | change
    assert events.link_actions(
        opta.with_link_context(stream(event(1, "pass", "a"), shot))
    ).is_empty()


@pytest.mark.parametrize(
    "kind", ["out", "offside_pass", "coverage_interruption", "period_end"]
)
def test_stoppage_without_player_resets_state(kind):
    assert events.link_actions(
        stream(event(1, "pass", "a"), event(2, kind, None), event(3, "shot", "b"))
    ).is_empty()


def test_restart_and_turnover_clear_previous_pass():
    data = stream(
        event(1, "pass", "a"),
        event(2, "interception", "x", team_id="other"),
        event(3, "shot", "b", qualifier_json='{"29": null}'),
        event(4, "pass", "d", qualifier_json='{"6":null}'),
        event(5, "shot", "e", is_own_goal=True),
    )
    links = events.link_actions(opta.with_link_context(data))
    assert links.filter(pl.col("link_type") != "reception").is_empty()
    assert links["action"].to_list() == ["dead_pass"]


def test_tagged_setup_and_configurable_window():
    data = opta.with_link_context(
        stream(
            event(1, "pass", "a", outcome=False, qualifier_json='{"210":"15"}'),
            event(2, "shot", "b", second=13, qualifier_json='{"29":null}'),
        )
    )
    assert events.link_actions(data)["link_type"].to_list() == ["shot_assist"]
    assert events.link_actions(data, assist_seconds=11).is_empty()
    with pytest.raises(ValueError, match="non-negative"):
        events.link_actions(data, creation_seconds=-1)


def test_pair_tackles_once_in_either_order_and_respect_opponent_flags():
    def tackle(i, **changes):
        return event(i, "tackle", "b", team_id="away", x=70.0, y=60.0) | changes

    attempt = event(2, "take_on", "a", outcome=False, qualifier_json='{"233":"7"}')
    data = stream(tackle(1), attempt, tackle(3))
    assert events.link_tackles(opta.with_link_context(data)).rows() == [
        ("m", "id-2", "id-3", "a", "b", "tackle", "take_on")
    ]
    assert events.link_tackles(data.head(2))["target_event_id"].item() == "id-1"
    for kwargs in [
        {"period": 2},
        {"team_id": "t"},
        {"second": 10},
        {"x": 30.0},
        {"match_id": "n"},
    ]:
        assert events.link_tackles(stream(attempt, tackle(3, **kwargs))).is_empty()
    assert events.link_tackles(
        opta.with_link_context(stream(attempt | {"qualifier_json": "{}"}, tackle(3)))
    ).is_empty()


@pytest.mark.parametrize("link", [events.link_actions, events.link_tackles])
def test_duplicate_key_rejected(link):
    row = event(1, "pass", "a")
    with pytest.raises(ValueError, match="Duplicate"):
        link(stream(row, row | {"event_index": 2}))

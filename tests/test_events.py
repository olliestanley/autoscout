"""Event ordering, enrichment and coverage across the three source files."""

import polars as pl
import pytest

from autoscout import events
from autoscout.data import pannadata
from autoscout.data.schema import EVENTS


@pytest.fixture
def cache(tmp_path):
    def write(name, frame):
        frame.with_columns(
            competition=pl.lit("EPL"), season=pl.lit("2025-2026")
        ).write_parquet(tmp_path / name)

    stats, shots = pannadata.ASSETS
    write(stats, pl.DataFrame({"match_id": ["m"], "match_date": ["2026-02-01Z"]}))
    raw = pl.DataFrame(
        {
            "match_id": ["m"] * 4,
            "event_id": [20.0, 14.0, 11.0, 5.0],
            "period_id": [16, 2, 2, 1],
            "minute": [0, 45, 45, 48],
            "second": [0, 2, 2, 0],
            "type_id": [34, 1, 15, 999],
            "team_id": ["t"] * 4,
            "player_id": ["", "p", "p", "p"],
            "player_name": ["", "A", "A", "A"],
            "outcome": [1, 1, 0, 1],
            "qualifier_json": ["", '{"2":null,"140":"0","141":"50"}', "", ""],
            "end_x": [0, 0, 0, 0],
            "end_y": [0, 50, 0, 0],
            "x": [0, 50, 90, 25],
            "y": [0, 50, 50, 25],
        }
    )
    write(pannadata.event_asset("eng1"), raw)
    write(
        shots,
        pl.DataFrame(
            {
                "match_id": ["m"],
                "event_id": [11],
                "team_id": ["t"],
                "player_id": ["p"],
                "type_id": [15],
                "xg": [0.3],
                "xgot": [0.1],
                "is_goal": [False],
                "body_part": ["Head"],
                "situation": ["OpenPlay"],
                "big_chance": [False],
                "is_own_goal": [False],
                "is_blocked": [False],
                "goalmouth_y": [50.0],
                "goalmouth_z": [20.0],
            }
        ),
    )
    return tmp_path


def test_load_preserves_clock_ties_and_enriches_only_the_matching_event(cache):
    stream = events.load("eng1", 2026, cache=cache)
    assert stream.schema == EVENTS
    assert stream.select(
        "event_index", "event_id", "event_type", "provider_xg"
    ).rows() == [
        (0, "20", "team_setup", None),
        (1, "5", "unknown", None),
        (2, "14", "pass", None),
        (3, "11", "shot", 0.3),
    ]
    assert stream.select("is_cross", "end_x", "end_y").rows()[2:] == [
        (True, 0, 50),
        (None, None, None),
    ]
    assert stream["player_id"][0] is None


def test_enrichment_rejects_a_different_shooter_with_the_same_event_key(cache):
    path = cache / pannadata.ASSETS[1]
    pl.read_parquet(path).with_columns(player_id=pl.lit("other")).write_parquet(path)
    with pytest.raises(ValueError, match="Conflicting shot"):
        events.load("eng1", 2026, cache=cache)


def test_audit_distinguishes_missing_matches_from_teams_with_no_attempts():
    stream = pl.DataFrame(
        {
            "match_id": ["m", "m"],
            "team_id": ["home", "away"],
            "event_type": ["shot", "pass"],
            "is_own_goal": [True, None],
            "is_goal": [True, None],
        }
    )
    appearances = pl.DataFrame(
        {
            "match_id": ["m", "m", "missing"],
            "team_id": ["home", "away", "home"],
            "shots": [0, 0, 0],
            "goals": [0, 0, 0],
        }
    )
    assert events.audit(stream, appearances).select(
        "match_id", "event_shots", "consistent"
    ).rows() == [("m", 0, True), ("m", 0, True), ("missing", None, False)]


def test_load_and_audit_use_canonical_goal_flag_without_provider_codes(tmp_path):
    class Provider:
        def load_events(self, cache, competition, season):
            return pl.DataFrame(
                [
                    dict(
                        competition=competition,
                        season=season,
                        match_id="m",
                        team_id="t",
                        event_id="goal-a",
                        event_index=0,
                        event_type="shot",
                        is_goal=True,
                        is_own_goal=False,
                    )
                ],
                schema=EVENTS,
            )

    stream = events.load("eng1", 2026, cache=tmp_path, provider=Provider())
    appearances = pl.DataFrame(
        {"match_id": ["m"], "team_id": ["t"], "shots": [1], "goals": [1]}
    )
    assert events.audit(stream, appearances)["consistent"].item()

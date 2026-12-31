import polars as pl

from autoscout.data import opta, position_group, season_positions


def test_position_groups():
    roles = pl.DataFrame(
        {
            "position": [
                "Goalkeeper",
                "Defender",
                "Defender",
                "Wing Back",
                "Midfielder",
                "Defensive Midfielder",
                "Midfielder",
                "Attacking Midfielder",
                "Striker",
                "Defender",
                "Substitute",
                "Unknown",
            ],
            "position_side": [
                "Centre",
                "Left/Centre",
                "Right",
                "Left",
                "Centre/Right",
                "Centre",
                "Left",
                "Centre",
                "Right",
                None,
                "",
                "Right",
            ],
        }
    )
    assert roles.select(position_group()).to_series().to_list() == [
        "GK",
        "CB",
        "FB",
        "FB",
        "CM",
        "CM",
        "FW",
        "FW",
        "ST",
        None,
        None,
        None,
    ]


def test_start_minutes_precede_estimates_and_ties_are_deterministic():
    matches = pl.DataFrame(
        [
            ("a", "red", "p", "Defender", "Left", "3", None, 20),
            ("b", "red", "p", "Defender", "Centre", "5", None, 20),
            ("c", "blue", "p", "Striker", "Centre", "9", None, 90),
            ("a", "red", "q", "Substitute", "", "", None, 70),
            ("a", "red", "r", "Substitute", "", "", "Goalkeeper", 15),
            ("a", "red", "s", "Substitute", "", "", None, 5),
            ("a", "blue", "t", "Striker", "Centre", "3", None, 90),
            ("a", "red", "u", "Substitute", "", "", None, 70),
            ("b", "red", "u", "Midfielder", "Centre", "8", None, 10),
        ],
        schema=[
            "match_id",
            "team_id",
            "player_id",
            "position",
            "position_side",
            "formation_place",
            "sub_position",
            "minutes",
        ],
        orient="row",
    )
    incoming = opta.with_link_context(
        pl.DataFrame(
            {
                "match_id": ["a"] * 3,
                "team_id": ["red"] * 3,
                "player_id": ["q", "r", "u"],
                "event_type": ["player_on"] * 3,
                "qualifier_json": ['{"145":"3"}'] * 3,
            }
        )
    )
    result = season_positions(matches.reverse(), incoming)
    assert result.rows() == [
        ("blue", "p", "ST", False),
        ("blue", "t", "ST", False),
        ("red", "p", "CB", False),
        ("red", "q", "FB", True),
        ("red", "r", "GK", True),
        ("red", "s", None, None),
        ("red", "u", "CM", False),
    ]
    assert season_positions(matches, by_team=False).rows()[:2] == [
        ("p", "ST", False),
        ("q", None, None),
    ]

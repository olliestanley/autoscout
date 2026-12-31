"""Validate the published release against a complete Premier League season."""

from pathlib import Path

import pytest

from autoscout import events
from autoscout.data import pannadata, season_players, team_matches


@pytest.mark.integration
def test_live_premier_league():
    cache = Path("data/pannadata/cache")
    pannadata.refresh(cache, events_for="eng1")
    matches = pannadata.load_matches(cache, "eng1", 2026)
    teams = team_matches(matches)
    players = season_players(matches)
    print(
        f"{matches['match_id'].n_unique()} matches through {matches['date'].max()}, "
        f"{players['player_id'].n_unique()} players, "
        f"{teams['xg_for'].is_not_null().mean():.1%} team xG coverage"
    )
    assert matches["match_id"].n_unique() == 380
    assert teams["team_id"].n_unique() == 20
    assert teams.group_by("team_id").len()["len"].eq(38).all()
    assert matches["date"].str.contains(r"^(2025|2026)-").all()
    assert not matches.select("match_id", "player_id").is_duplicated().any()
    assert matches["minutes"].gt(0).all()
    assert players["goals"].sum() == matches["goals"].sum() > 0
    assert players["passes_pct"].drop_nulls().is_between(0, 100).all()
    assert teams["xg_for"].is_not_null().mean() >= 0.95
    assert teams["xg_for"].sum() == pytest.approx(teams["xg_against"].sum())
    scored = matches.drop_nulls(["xg", "npxg"])
    assert (scored["xg"] >= scored["npxg"]).all()
    assert scored["npxg"].sum() > 0

    stream = events.load("eng1", 2026, cache=cache)
    coverage = events.audit(stream, matches)
    print(
        f"{stream.height:,} events, {coverage['consistent'].mean():.2%} team-matches reconciled"
    )
    assert coverage.height == 760
    assert coverage["consistent"].mean() >= 0.99
    assert stream["date"].null_count() == 0

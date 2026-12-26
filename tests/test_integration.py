"""Validate the published release against a complete Premier League season."""

from pathlib import Path

import pytest

from autoscout.data import pannadata


@pytest.mark.integration
def test_live_premier_league():
    cache = Path("data/pannadata/cache")
    pannadata.refresh(cache)
    matches = pannadata.load_matches(cache, "eng1", 2026)
    teams = pannadata.team_matches(matches)
    players = pannadata.season_players(matches)
    print(
        f"{matches.match_id.nunique()} matches through {matches.date.max()}, "
        f"{players.player_id.nunique()} players, "
        f"{teams.xg_for.notna().mean():.1%} team xG coverage"
    )
    assert matches.match_id.nunique() == 380
    assert teams.team_id.nunique() == 20
    assert teams.groupby("team_id").size().eq(38).all()
    assert matches.date.str.startswith(("2025-", "2026-")).all()
    assert not matches.duplicated(["match_id", "player_id"]).any()
    assert matches.minutes.gt(0).all()
    assert players.goals.sum() == matches.goals.sum() > 0
    assert players.passes_pct.dropna().between(0, 100).all()
    assert teams.xg_for.notna().mean() >= 0.95
    assert teams.xg_for.sum() == pytest.approx(teams.xg_against.sum())
    scored = matches.dropna(subset=["xg", "npxg"])
    assert (scored.xg >= scored.npxg).all()
    assert scored.npxg.sum() > 0

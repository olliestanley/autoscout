import io
import json

import pandas as pd
import pytest

from autoscout.data import pannadata as panna


@pytest.fixture
def sample():
    rows = []
    for match, team, player, minutes, shots, passes, completed in [
        ("b", "red", "p", 30, 1, 10, 10),
        ("b", "blue", "q", 90, 0, 20, 10),
        ("a", "red", "p", 90, 1, 30, 10),
        ("a", "blue", "q", 90, 0, 20, 10),
        ("a", "red", "r", 0, 0, 0, 0),
    ]:
        row = dict.fromkeys(panna.COUNTS, 0)
        row.update(
            match_id=match,
            team_id=team,
            team_name=team,
            player_id=player,
            player_name="Same Name",
            match_date="2026-08-0" + ("1" if match == "a" else "8") + "Z",
            mins_played=minutes,
            position="Midfielder" if minutes == 90 else "Substitute",
            total_scoring_att=shots,
            total_pass=passes,
            accurate_pass=completed,
        )
        rows.append(row)
    shots = pd.DataFrame(
        [["a", "red", "p", "Penalty", 0.8], ["b", "red", "p", "OpenPlay", 0.2]],
        columns=[*panna.KEY, "situation", "xg"],
    )
    return pd.DataFrame(rows), shots


def test_tables(sample):
    matches = panna.player_matches(*sample)
    assert len(matches) == 4
    players = panna.season_players(matches).set_index("player_id")
    assert len(players) == 2
    assert players.loc[
        "p", ["minutes", "passes_pct", "position", "xg", "npxg"]
    ].tolist() == [120, 50, "Midfielder", 1, 0.2]
    teams = panna.team_matches(matches)
    blue = teams[teams.team == "blue"]
    assert blue.opponent.tolist() == ["red", "red"]
    assert blue.xg_against.tolist() == [0.8, 0.2]
    assert blue.xg_for.tolist() == [0, 0]


@pytest.mark.parametrize("missing", ["value", "event"])
def test_incomplete_shots(sample, missing):
    stats, shots = sample
    if missing == "value":
        shots.loc[1, "xg"] = float("nan")
    else:
        shots = shots.iloc[:1]
    matches = panna.player_matches(stats, shots)
    players = panna.season_players(matches)
    assert players.loc[players.player_id == "p", ["xg", "npxg"]].isna().all().all()
    assert panna.team_matches(matches).xg_against.isna().sum() == 1


def test_refresh(tmp_path, monkeypatch):
    assets = [
        dict(name=name, updated_at="v1", size=2, browser_download_url=name)
        for name in panna.ASSETS
    ]
    downloads = []

    def fetch(url, timeout):
        if url == panna.RELEASE:
            return io.BytesIO(json.dumps({"assets": assets}).encode())
        downloads.append(url)
        return io.BytesIO(b"ok")

    monkeypatch.setattr(panna, "urlopen", fetch)
    panna.refresh(tmp_path)
    panna.refresh(tmp_path)
    assert downloads == list(panna.ASSETS)
    assets[1]["updated_at"] = "v2"
    panna.refresh(tmp_path)
    assert downloads == [*panna.ASSETS, panna.ASSETS[1]]
    assets[0].update(size=3, updated_at="v3")
    with pytest.raises(ValueError, match="Incomplete"):
        panna.refresh(tmp_path)
    assert (tmp_path / panna.ASSETS[0]).read_bytes() == b"ok"


def test_parquet(tmp_path, sample):
    pl = pytest.importorskip("polars")
    for name, frame in zip(panna.ASSETS, sample, strict=True):
        table = pl.DataFrame(
            frame.rename(columns={"mins_played": "minsPlayed"}).to_dict("list")
        )
        table.with_columns(
            competition=pl.lit("EPL"), season=pl.lit("2026-2027")
        ).write_parquet(tmp_path / name)
    assert len(panna.load_matches(tmp_path, "eng1", 2027)) == 4
    with pytest.raises(ValueError, match="No appearances"):
        panna.load_matches(tmp_path, "eng1", 2026)


def test_unmatched_shooter(sample):
    stats, shots = sample
    shots.loc[len(shots)] = ["a", "red", "r", "OpenPlay", 0.3]
    matches = panna.player_matches(stats, shots)
    teams = panna.team_matches(matches)
    assert teams.xg_for.isna().sum() == 1
    assert teams.xg_against.isna().sum() == 1
    assert matches.xg.notna().all()

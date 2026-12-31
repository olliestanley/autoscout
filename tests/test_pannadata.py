import io
import json

import polars as pl
import pytest

from autoscout.data import pannadata as panna
from autoscout.data import schema, season_players, team_matches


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
    shots = pl.DataFrame(
        [
            ["a", "red", "p", "Penalty", 0.8, False],
            ["b", "red", "p", "OpenPlay", 0.2, False],
        ],
        schema=[*schema.PLAYER_MATCH_KEY, "situation", "xg", "is_own_goal"],
        orient="row",
    )
    return pl.DataFrame(rows), shots


def test_tables(sample):
    matches = panna.player_matches(*sample)
    assert matches.schema == schema.PLAYER_MATCHES
    assert len(matches) == 4
    players = season_players(matches)
    assert players.schema == schema.PLAYERS
    assert len(players) == 2
    assert (
        players.filter(pl.col("player_id") == "p")
        .select("minutes", "passes_pct", "position", "xg", "npxg")
        .row(0)
    ) == (120, 50, "Midfielder", 1, 0.2)
    teams = team_matches(matches)
    assert teams.schema == schema.TEAM_MATCHES
    blue = teams.filter(pl.col("team") == "blue")
    assert blue["opponent"].to_list() == ["red", "red"]
    assert blue["xg_against"].to_list() == [0.8, 0.2]
    assert blue["xg_for"].to_list() == [0, 0]
    assert blue["passes"].to_list() == [20, 20]
    assert blue["pass_share_pct"].to_list() == pytest.approx([40, 200 / 3])
    assert teams.group_by("match_id").agg(pl.col("pass_share_pct").sum())[
        "pass_share_pct"
    ].to_list() == pytest.approx([100, 100])


def test_pass_share_is_missing_for_both_teams_when_one_has_no_passes(sample):
    matches = panna.player_matches(*sample).with_columns(
        pl.when((pl.col("match_id") == "a") & (pl.col("team_id") == "red"))
        .then(0)
        .otherwise(pl.col("passes"))
        .alias("passes")
    )
    teams = team_matches(matches)

    assert teams.filter(pl.col("match_id") == "a")["pass_share_pct"].to_list() == [
        None,
        None,
    ]
    assert teams.filter(pl.col("match_id") == "b")["pass_share_pct"].null_count() == 0


@pytest.mark.parametrize("missing", ["null", "nan", "event"])
def test_incomplete_shots(sample, missing):
    stats, shots = sample
    if missing == "event":
        shots = shots.head(1)
    else:
        shots[1, "xg"] = float("nan") if missing == "nan" else None
    matches = panna.player_matches(stats, shots)
    player = season_players(matches).filter(pl.col("player_id") == "p")
    assert player.select("xg", "npxg").row(0) == (None, None)
    assert team_matches(matches)["xg_against"].null_count() == 1


def test_own_goal_does_not_invalidate_a_real_shot(sample):
    stats, shots = sample
    # The scorer also attempted a regular shot whose own-goal flag is unknown.
    shots[1, "is_own_goal"] = None
    shots = shots.vstack(
        pl.DataFrame(
            [("b", "red", "p", "OpenPlay", None, True)],
            schema=shots.schema,
            orient="row",
        )
    )
    matches = panna.player_matches(stats, shots)
    player = season_players(matches).filter(pl.col("player_id") == "p")
    assert player.select("shots", "xg", "npxg").row(0) == (2, 1.0, 0.2)
    blue = team_matches(matches).filter(pl.col("team_id") == "blue")
    assert blue["xg_against"].to_list() == [0.8, 0.2]


def test_refresh_reuses_unchanged_assets_and_preserves_cache_on_failed_update(
    tmp_path, monkeypatch
):
    first, second = panna.ASSETS
    payloads = {first: b"first", second: b"second"}
    assets = [
        dict(name=name, updated_at="v1", size=len(payload), browser_download_url=name)
        for name, payload in payloads.items()
    ]
    downloads = []

    def fetch(url, timeout):
        if url == panna.RELEASE:
            return io.BytesIO(json.dumps({"assets": assets}).encode())
        downloads.append(url)
        return io.BytesIO(payloads[url])

    monkeypatch.setattr(panna, "urlopen", fetch)
    panna.refresh(tmp_path)
    panna.refresh(tmp_path)
    assert downloads == [first, second]

    assets[1]["updated_at"] = "v2"
    payloads[second] = b"SECOND"
    panna.refresh(tmp_path)
    assert downloads == [first, second, second]
    assert (tmp_path / second).read_bytes() == b"SECOND"

    stamp = tmp_path / "release.json"
    previous_stamp = stamp.read_bytes()
    assets[0]["updated_at"] = "v2"
    assets[1]["updated_at"] = "v3"
    payloads.update({first: b"FIRST", second: b"short"})
    downloads.clear()

    with pytest.raises(ValueError, match=f"Incomplete Pannadata download: {second}"):
        panna.refresh(tmp_path)

    assert downloads == [first, second]
    assert (tmp_path / first).read_bytes() == b"first"
    assert (tmp_path / second).read_bytes() == b"SECOND"
    assert stamp.read_bytes() == previous_stamp


def test_load_matches_filters_both_parquets_by_competition_and_season(tmp_path, sample):
    for name, frame in zip(panna.ASSETS, sample, strict=True):
        table = frame.rename({"mins_played": "minsPlayed"}, strict=False)
        pl.concat(
            [
                table.with_columns(
                    competition=pl.lit("EPL"), season=pl.lit("2026-2027")
                ),
                table.with_columns(
                    competition=pl.lit("La_Liga"), season=pl.lit("2026-2027")
                ),
                table.with_columns(
                    competition=pl.lit("EPL"), season=pl.lit("2027-2028")
                ),
            ]
        ).write_parquet(tmp_path / name)

    matches = panna.load_matches(tmp_path, "eng1", 2027)

    assert matches.select("match_id", "player_id", "xg").sort(
        "match_id", "player_id"
    ).rows() == [("a", "p", 0.8), ("a", "q", 0.0), ("b", "p", 0.2), ("b", "q", 0.0)]
    with pytest.raises(ValueError, match="No appearances"):
        panna.load_matches(tmp_path, "eng1", 2026)


def test_unmatched_shooter(sample):
    stats, shots = sample
    shots = shots.vstack(
        pl.DataFrame(
            [("a", "red", "r", "OpenPlay", 0.3, False)],
            schema=shots.schema,
            orient="row",
        )
    )
    matches = panna.player_matches(stats, shots)
    teams = team_matches(matches)
    assert teams["xg_for"].null_count() == 1
    assert teams["xg_against"].null_count() == 1
    assert matches["xg"].null_count() == 0


def test_offline_export_fingerprints_only_inputs_and_outputs_used(
    sample, tmp_path, monkeypatch
):
    import hashlib
    import sys

    from autoscout import cli

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys, "argv", ["autoscout", "download", "--season", "2027", "--offline"]
    )
    cache = tmp_path / "data/pannadata/cache"
    cache.mkdir(parents=True)
    for name, frame in zip(panna.ASSETS, sample, strict=True):
        frame.with_columns(
            competition=pl.lit("EPL"), season=pl.lit("2026-2027")
        ).write_parquet(cache / name)
    (cache / "release.json").write_text(
        json.dumps({panna.ASSETS[0]: "v1", "events_EPL.parquet": "other"})
    )
    cli.main()
    output = cache.parent / "eng1/2027"
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["sources"].keys() == set(panna.ASSETS)
    assert manifest["sources"][panna.ASSETS[0]]["revision"] == "v1"
    assert manifest["sources"][panna.ASSETS[1]]["revision"] is None
    assert manifest["outputs"]["players.csv"]["rows"] == 2
    for directory, files in [
        (cache, manifest["sources"]),
        (output, manifest["outputs"]),
    ]:
        for name, meta in files.items():
            assert (
                meta["sha256"]
                == hashlib.sha256((directory / name).read_bytes()).hexdigest()
            )


def test_extended_counts_and_formation_metadata(tmp_path, sample):
    stats, shots = sample
    stats.with_columns(
        competition=pl.lit("EPL"),
        season=pl.lit("2026-2027"),
        progressiveCarries=pl.Series([1.0, None, 2.0, float("nan"), 99.0]),
        totalContest=pl.lit(4),
        wonContest=pl.lit(2),
        shots_on_target_unused=pl.lit(99),
        ontargetScoringAtt=pl.lit(1),
        saves=pl.lit(3),
        total_tackle=pl.lit(5),
        yellowCard=pl.lit(1),
        formation_place=pl.lit("6"),
        formationPlace=pl.lit(9.0),
        position_side=pl.lit("Left/Centre"),
    ).write_parquet(tmp_path / panna.ASSETS[0])
    shots.with_columns(
        competition=pl.lit("EPL"), season=pl.lit("2026-2027")
    ).write_parquet(tmp_path / panna.ASSETS[1])
    matches = panna.load_matches(tmp_path, "eng1", 2027)
    assert matches.schema == schema.PLAYER_MATCHES
    assert matches.select("formation_place", "position_side").unique().rows() == [
        ("6", "Left/Centre")
    ]
    players = season_players(matches)
    assert players.schema == schema.PLAYERS
    assert players.sort("player_id")["progressive_carries"].to_list() == [3, 0]
    assert players.select(
        "take_ons",
        "take_ons_won",
        "shots_on_target",
        "saves",
        "tackles",
        "yellow_cards",
    ).unique().rows() == [(8, 4, 2, 6, 10, 2)]
    assert players["keeper_sweeps"].null_count() == 2
    assert set(panna.EXTRA_COUNTS.values()) == set(schema.EXTRA_STATS)


def test_missing_extended_counts_remain_unknown(sample):
    stats, shots = sample
    first = panna.player_matches(stats.head(2), shots)
    second = panna.player_matches(stats.tail(3).with_columns(carries=pl.lit(5)), shots)
    assert first["carries"].null_count() == 2
    assert season_players(pl.concat([first, second]))["carries"].null_count() == 2


def test_event_season_totals_require_complete_appearances(sample):
    matches = panna.player_matches(*sample)
    stats = matches.select(*schema.PLAYER_MATCH_KEY, sca=pl.lit(2.0))
    assert season_players(matches, event_stats=stats)["sca"].to_list() == [4, 4]
    partial = season_players(matches, event_stats=stats.slice(1))
    assert partial["sca"].null_count() == 1
    assert partial["sca"].sum() == 4

"""Additive player-match measures from a canonical event stream."""

import polars as pl

from autoscout.data.schema import PLAYER_MATCH_KEY
from autoscout.stats import CREATION_TYPES, EVENT_STATS

from . import geometry as geo
from .linking import link_actions, link_tackles

_YARD = 0.9144
_KEYS = PLAYER_MATCH_KEY


def _total(value: pl.Expr) -> pl.Expr:
    """Empty selections count as zero. Incomplete selections stay unknown."""
    numeric = value.cast(pl.Float64)
    return pl.when(numeric.is_finite().fill_null(False).all()).then(numeric.sum())


def _third_entry() -> pl.Expr:
    return (pl.col("x") < 200 / 3) & (pl.col("end_x") >= 200 / 3)


def _forward(pitch: geo.Pitch) -> pl.Expr:
    return ((pl.col("end_x") - pl.col("x")) * pitch.length / 100).clip(0)


def _passes(stream: pl.DataFrame, pitch: geo.Pitch) -> pl.DataFrame:
    restart = pl.col("is_throw_in").fill_null(False) | pl.col("is_goal_kick").fill_null(
        False
    )
    if "is_restart" in stream.columns:
        restart |= pl.col("is_restart").fill_null(False)
    return stream.filter(pl.col("event_type") == "pass").with_columns(
        live=~restart,
        length=geo.action_length(pitch=pitch),
        entry=geo.enters_penalty_area(pitch=pitch),
        progressive=pl.col("outcome")
        & ~restart
        & (
            ((pl.col("x") >= 40) & (geo.progression(pitch=pitch) >= 10 * _YARD))
            | geo.enters_penalty_area(pitch=pitch)
        ),
    )


def _passing(passes: pl.DataFrame, pitch: geo.Pitch) -> pl.DataFrame:
    ok = pl.col("outcome")
    live = pl.col("live")
    length = pl.col("length")
    bands = {
        "short": length.is_between(5 * _YARD, 15 * _YARD, closed="left"),
        "medium": length.is_between(15 * _YARD, 30 * _YARD),
        "long": length > 30 * _YARD,
    }
    metrics = {
        "event_passes_completed": ok,
        "live_passes": live,
        "dead_passes": ~live,
        "pass_distance": pl.when(ok).then(length).when(~ok).then(0),
        "forward_pass_distance": pl.when(ok).then(_forward(pitch)).when(~ok).then(0),
        "progressive_passes": pl.col("progressive"),
        "passes_into_final_third": ok & live & _third_entry(),
        "passes_into_box": ok & live & pl.col("entry"),
        "crosses_into_box": ok & live & pl.col("entry") & pl.col("is_cross"),
        "switches": (pl.col("end_y") - pl.col("y")).abs() * pitch.width / 100
        >= 40 * _YARD,
        "throw_ins": pl.col("is_throw_in"),
    }
    for band, in_band in bands.items():
        metrics[f"{band}_passes"] = in_band
        metrics[f"{band}_passes_completed"] = in_band & ok
    return passes.group_by(_KEYS).agg(
        event_passes=pl.len(), **{k: _total(v) for k, v in metrics.items()}
    )


def _creation(stream: pl.DataFrame, links: pl.DataFrame) -> pl.DataFrame:
    shots = stream.filter(pl.col("event_type") == "shot").select(
        "match_id",
        "team_id",
        "is_goal",
        "provider_xg",
        target_event_id=pl.col("event_id"),
    )
    linked = (
        links.filter(pl.col("link_type").is_in(["creation", "shot_assist"]))
        .join(shots, on=["match_id", "target_event_id"], validate="m:1")
        .rename({"source_player_id": "player_id"})
    )
    assisted = pl.col("link_type") == "shot_assist"
    created = pl.col("link_type") == "creation"
    action = pl.col("action").replace(
        {"pass": "live_pass", "tackle": "defensive", "interception": "defensive"}
    )
    measures = {
        "assisted_shots": assisted,
        "xag": pl.col("provider_xg").filter(assisted),
    }
    for tag, flag in (("sca", created), ("gca", created & pl.col("is_goal"))):
        measures[tag] = flag
        for kind in CREATION_TYPES:
            measures[f"{tag}_{kind}"] = flag & (action == kind)
    return linked.group_by(_KEYS).agg(**{k: _total(v) for k, v in measures.items()})


def _movement(
    stream: pl.DataFrame, passes: pl.DataFrame, links: pl.DataFrame, pitch: geo.Pitch
) -> pl.DataFrame:
    clock = pl.col("minute").cast(pl.Int32) * 60 + pl.col("second")
    is_pass = pl.col("event_type") == "pass"
    starts = stream.select(
        "match_id",
        source_event_id=pl.col("event_id"),
        start=clock,
        x=pl.when(is_pass).then(pl.col("end_x")).otherwise(pl.col("x")),
        y=pl.when(is_pass).then(pl.col("end_y")).otherwise(pl.col("y")),
    )
    ends = stream.select(
        *_KEYS,
        target_event_id=pl.col("event_id"),
        stop=clock,
        end_x=pl.col("x"),
        end_y=pl.col("y"),
    )
    moves = (
        links.filter(pl.col("link_type").is_in(["reception", "continuation"]))
        .join(starts, on=["match_id", "source_event_id"], validate="m:1")
        .join(ends, on=["match_id", "target_event_id"], validate="m:1")
        .join(
            passes.select(
                "match_id", "progressive", source_event_id=pl.col("event_id")
            ),
            on=["match_id", "source_event_id"],
            how="left",
            validate="m:1",
        )
        .with_columns(length=geo.action_length(pitch=pitch))
    )
    reception = pl.col("link_type") == "reception"
    carry = (pl.col("stop") - pl.col("start") <= 10) & pl.col("length").is_between(
        _YARD, 60 * _YARD
    )
    return moves.group_by(_KEYS).agg(
        passes_received=_total(reception),
        progressive_passes_received=_total(reception & pl.col("progressive")),
        inferred_carries=_total(carry),
        carry_distance=_total(pl.when(~carry).then(0).otherwise(pl.col("length"))),
        forward_carry_distance=_total(
            pl.when(carry).then(_forward(pitch)).when(~carry).then(0)
        ),
        carries_into_final_third=_total(carry & _third_entry()),
        carries_into_box=_total(carry & geo.enters_penalty_area(pitch=pitch)),
    )


def player_stats(
    stream: pl.DataFrame, *, pitch: geo.Pitch = geo.DEFAULT_PITCH
) -> pl.DataFrame:
    """Return additive event totals by match, team and player, with distances in metres.

    Use a full single-season stream. Include opta.with_link_context for Opta
    restarts, assisted shots and duel flags. Without is_assisted, xAG and
    assisted_shots are null. Missing coordinates can invalidate distance
    totals. A player absent from the stream has no row. Audit coverage before
    joining appearances. See README for the inference thresholds.
    """
    links = link_actions(stream)
    tackles = link_tackles(stream)
    actors = stream.drop_nulls(_KEYS)
    passes = _passes(actors, pitch)
    kind = pl.col("event_type")
    shot = (kind == "shot") & ~pl.col("is_own_goal").fill_null(False)
    non_penalty = shot & (pl.col("situation") != "Penalty")
    tackle = kind == "tackle"
    x = pl.col("x")
    totals = actors.group_by(_KEYS).agg(
        offside_passes=(kind == "offside_pass").sum(),
        non_penalty_shots=_total(non_penalty),
        non_penalty_shot_distance=_total(
            pl.when(non_penalty)
            .then(geo.distance_to_goal(pitch=pitch))
            .when(~non_penalty)
            .then(0)
        ),
        xgot=_total(pl.col("provider_xgot").filter(shot)),
        tackles_defensive_third=_total(tackle & (x < 100 / 3)),
        tackles_middle_third=_total(
            tackle & x.is_between(100 / 3, 200 / 3, closed="left")
        ),
        tackles_attacking_third=_total(tackle & (x >= 200 / 3)),
    )
    for side, stat in [("source", "take_ons_tackled"), ("target", "dribblers_tackled")]:
        pairs = tackles.group_by("match_id", player_id=pl.col(f"{side}_player_id")).len(
            stat
        )
        totals = totals.join(
            pairs, on=["match_id", "player_id"], how="left", validate="m:1"
        ).with_columns(pl.col(stat).fill_null(0))
    for frame in (
        _passing(passes, pitch),
        _creation(stream, links),
        _movement(stream, passes, links, pitch),
    ):
        # Only absent groups are zero. Null measurements within groups stay null.
        totals = (
            totals.join(
                frame.with_columns(observed=pl.lit(True)),
                on=_KEYS,
                how="left",
                validate="1:1",
            )
            .with_columns(
                pl.when(pl.col("observed"))
                .then(pl.col([k for k in frame.columns if k not in _KEYS]))
                .otherwise(0)
            )
            .drop("observed")
        )
    if "is_assisted" not in stream.columns:
        totals = totals.with_columns(
            pl.lit(None, dtype=pl.Float64).alias(k) for k in ("xag", "assisted_shots")
        )
    return totals.select(*_KEYS, pl.col(list(EVENT_STATS)).cast(pl.Float64)).sort(_KEYS)

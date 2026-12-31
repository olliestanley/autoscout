"""Inferred action relationships for one competition-season of canonical events."""

from typing import NamedTuple

import polars as pl

from autoscout.data.schema import EVENT_KEY

_LINKS = {
    "match_id": pl.String,
    "source_event_id": pl.String,
    "target_event_id": pl.String,
    "source_player_id": pl.String,
    "target_player_id": pl.String,
    "link_type": pl.String,
    "action": pl.String,
}
_STOPS = {
    "out",
    "offside_pass",
    "corner_awarded",
    "period_end",
    "drop_ball",
    "referee_drop_ball",
    "coverage_interruption",
}
_ACTIONS = {
    "pass",
    "take_on",
    "foul",
    "tackle",
    "interception",
    "save",
    "claim",
    "clearance",
    "shot",
    "punch",
    "aerial",
    "ball_recovery",
    "dispossessed",
    "keeper_pickup",
    "smother",
    "keeper_sweeper",
    "turnover",
    "ball_touch",
    "blocked_pass",
}


class _Action(NamedTuple):
    event: str
    player: str
    team: str
    time: int
    kind: str

    def link(
        self, match: str, target: str, player: str, relation: str
    ) -> tuple[str, ...]:
        return (match, self.event, target, self.player, player, relation, self.kind)


def _ordered(stream: pl.DataFrame) -> pl.DataFrame:
    if stream.select(
        pl.any_horizontal(pl.col(*EVENT_KEY, "event_index").is_null()).any()
    ).item():
        raise ValueError("Links require match IDs, event IDs and event indices")
    if (
        stream.select(EVENT_KEY).is_duplicated().any()
        or stream.select("match_id", "event_index").is_duplicated().any()
    ):
        raise ValueError("Duplicate event ID or index within a match")
    return stream.sort("match_id", "event_index")


def link_actions(
    stream: pl.DataFrame,
    *,
    reception_seconds: int = 12,
    assist_seconds: int = 12,
    creation_seconds: int = 20,
    foul_seconds: int = 65,
) -> pl.DataFrame:
    """Infer receptions, shot assists and up to two creating actions per shot.

    Each link goes from an earlier action to a later action within a period.
    A reception targets the next eligible on-ball event by another teammate.
    A continuation connects successful control to the same player's next
    action within the reception window. Both can inform carry estimates.
    Shot assists require an is_assisted flag on the shot. For Opta feeds,
    pass opta.with_link_context(stream) to provide this and the optional
    is_restart and is_setup flags. Creation links are independent of assists.
    Join targets to shots for goals or xG. Missing actors and stoppages
    break sequences. Timestamps are approximate and do not establish causality.
    """
    if min(reception_seconds, assist_seconds, creation_seconds, foul_seconds) < 0:
        raise ValueError("Link windows must be non-negative")
    flags = ["is_restart", "is_assisted", "is_setup"]
    data = (
        _ordered(stream)
        .filter(pl.col("event_type").is_in(_ACTIONS | _STOPS))
        .select(
            "match_id",
            "event_id",
            "period",
            "minute",
            "second",
            "team_id",
            "player_id",
            "event_type",
            "outcome",
            "is_own_goal",
            "is_goal",
            "is_throw_in",
            "is_goal_kick",
            *(
                pl.col(k) if k in stream.columns else pl.lit(False).alias(k)
                for k in flags
            ),
        )
    )
    links = []
    chain: list[_Action] = []
    pending: _Action | None = None
    control: _Action | None = None
    setup: _Action | None = None
    previous = None
    for (
        match,
        event,
        period,
        minute,
        second,
        team,
        player,
        kind,
        ok,
        own,
        goal,
        throw,
        kick,
        restart,
        assisted,
        tagged,
    ) in data.iter_rows():
        boundary = (match, period)
        stop = kind in _STOPS or None in (period, minute, second, team, player)
        if stop or previous != boundary:
            chain.clear()
            pending = setup = control = None
        previous = boundary
        if stop:
            continue
        now = minute * 60 + second
        dead = kind == "pass" and (restart or throw or kick)
        if dead:
            chain = [a for a in chain[-1:] if a.kind == "foul" and a.team == team]
            pending = setup = control = None
        if kind != "foul" and (kind != "aerial" or ok):
            if (
                pending
                and pending.team == team
                and pending.player != player
                and 0 <= now - pending.time <= reception_seconds
            ):
                links.append(pending.link(match, event, player, "reception"))
            pending = None
            if (
                control
                and control.team == team
                and control.player == player
                and 0 <= now - control.time <= reception_seconds
            ):
                links.append(control.link(match, event, player, "continuation"))
            control = None
        if ok and kind in {
            "take_on",
            "tackle",
            "interception",
            "ball_recovery",
            "ball_touch",
        }:
            control = _Action(event, player, team, now, kind)

        # A new controlled possession invalidates earlier setup candidates.
        if kind in {
            "pass",
            "shot",
            "interception",
            "clearance",
            "ball_recovery",
            "keeper_pickup",
            "claim",
            "smother",
        } or (kind in {"tackle", "take_on", "ball_touch"} and ok):
            if chain and chain[-1].team != team:
                chain.clear()
            if setup and setup.team != team:
                setup = None

        action = None
        if kind == "pass":
            candidate = _Action(
                event, player, team, now, "dead_pass" if dead else "pass"
            )
            setup = candidate if ok or tagged else None
            if ok:
                pending = candidate
                action = candidate
            else:
                chain.clear()
        elif kind == "shot":
            if not own:
                if (
                    assisted
                    and setup
                    and setup.team == team
                    and setup.player != player
                    and 0 <= now - setup.time <= assist_seconds
                ):
                    links.append(setup.link(match, event, player, "shot_assist"))
                for a in chain:
                    window = foul_seconds if a.kind == "foul" else creation_seconds
                    if a.team == team and 0 <= now - a.time <= window:
                        links.append(a.link(match, event, player, "creation"))
                action = _Action(event, player, team, now, kind)
            setup = None
            if own or goal:
                chain.clear()
                action = None
        elif kind in {"tackle", "interception"} or (ok and kind in {"take_on", "foul"}):
            action = _Action(event, player, team, now, kind)
        if action:
            chain = chain[-1:] + [action]
    return pl.DataFrame(links, schema=_LINKS, orient="row")


def link_tackles(
    stream: pl.DataFrame, *, seconds: int = 2, tolerance: float = 1.0
) -> pl.DataFrame:
    """Pair failed take-ons with opposing tackles once, in either feed order.

    Compare adjacent duel events using rotated pitch percentages. Prefer
    tackles recorded after the take-on. If supplied, has_opponent_link must
    be true on the take-on. Link direction is always take-on to tackle.
    """
    if seconds < 0 or tolerance <= 0:
        raise ValueError("Expected non-negative seconds and positive tolerance")
    duels = (
        _ordered(stream)
        .filter(
            pl.col("event_type").is_in(["take_on", "tackle", "dispossessed", *_STOPS])
        )
        .with_row_index("idx")
    )
    used: set[int] = set()
    links = []
    for step in (-1, 1):

        def adjacent(name: str, offset: int = step) -> pl.Expr:
            return pl.col(name).shift(offset)

        pairs = duels.filter(
            pl.col("event_type") == "take_on",
            ~pl.col("outcome"),
            pl.col("has_opponent_link")
            if "has_opponent_link" in duels.columns
            else pl.lit(True),
            adjacent("event_type") == "tackle",
            pl.col("match_id") == adjacent("match_id"),
            pl.col("period") == adjacent("period"),
            pl.col("team_id") != adjacent("team_id"),
            pl.col("player_id") != adjacent("player_id"),
            (
                (pl.col("minute") - adjacent("minute")) * 60
                + pl.col("second")
                - adjacent("second")
            ).abs()
            <= seconds,
            (pl.col("x") + adjacent("x") - 100).abs() < tolerance,
            (pl.col("y") + adjacent("y") - 100).abs() < tolerance,
        )
        for index in pairs["idx"]:
            other = index - step
            if index in used or other in used:
                continue
            used.update((index, other))
            links.append(
                (
                    duels["match_id"][index],
                    duels["event_id"][index],
                    duels["event_id"][other],
                    duels["player_id"][index],
                    duels["player_id"][other],
                    "tackle",
                    "take_on",
                )
            )
    return pl.DataFrame(links, schema=_LINKS, orient="row")

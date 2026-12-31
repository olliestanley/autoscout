"""Metadata for player statistics. Names are canonical Polars column names."""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

POSITIONS = ("GK", "CB", "FB", "CM", "FW", "ST")


@dataclass(frozen=True, slots=True)
class Stat:
    """Aggregation describes how to pool disjoint totals before scaling."""

    name: str
    label: str
    category: str
    unit: str = "count"
    aggregation: Literal["sum", "ratio"] = "sum"
    per_90: bool = True
    positions: tuple[str, ...] = POSITIONS
    estimated: bool = False


_GROUPS = {
    "playing_time": [
        "games",
        "minutes",
        "starts",
        "substitute_appearances",
        "substitutions_off",
    ],
    "shooting": [
        "att_bx_centre",
        "att_bx_left",
        "att_bx_right",
        "att_cmiss_high",
        "att_cmiss_high_left",
        "att_cmiss_high_right",
        "att_cmiss_left",
        "att_cmiss_right",
        "att_corner",
        "att_fastbreak",
        "att_freekick_goal",
        "att_freekick_miss",
        "att_freekick_post",
        "att_freekick_target",
        "att_goal_high_centre",
        "att_goal_high_left",
        "att_goal_high_right",
        "att_goal_low_centre",
        "att_goal_low_left",
        "att_goal_low_right",
        "att_hd_goal",
        "att_hd_miss",
        "att_hd_post",
        "att_hd_target",
        "att_ibox_blocked",
        "att_ibox_goal",
        "att_ibox_miss",
        "att_ibox_post",
        "att_ibox_target",
        "att_lf_goal",
        "att_lf_target",
        "att_lf_total",
        "att_lg_centre",
        "att_lg_left",
        "att_lg_right",
        "att_miss_high",
        "att_miss_high_left",
        "att_miss_high_right",
        "att_miss_left",
        "att_miss_right",
        "att_obox_blocked",
        "att_obox_goal",
        "att_obox_miss",
        "att_obox_post",
        "att_obox_target",
        "att_obp_goal",
        "att_obx_centre",
        "att_obx_left",
        "att_obx_right",
        "att_obxd_left",
        "att_obxd_right",
        "att_one_on_one",
        "att_openplay",
        "att_post_high",
        "att_post_left",
        "att_post_right",
        "att_rf_goal",
        "att_rf_target",
        "att_rf_total",
        "att_setpiece",
        "att_sv_high_centre",
        "att_sv_high_left",
        "att_sv_high_right",
        "att_sv_low_centre",
        "att_sv_low_left",
        "att_sv_low_right",
        "attempts_ibox",
        "attempts_obox",
        "big_chances_missed",
        "big_chances_scored",
        "blocked_scoring_att",
        "direct_corner_goals",
        "direct_setpiece_goals",
        "free_kick_shots",
        "goal_fastbreak",
        "goals",
        "goals_openplay",
        "headed_shots",
        "npxg",
        "penalties_hit_post",
        "penalties_off_target",
        "penalties_saved_by_keeper",
        "penalties_scored",
        "post_scoring_att",
        "shot_fastbreak",
        "shot_off_target",
        "shots",
        "shots_hit_woodwork",
        "shots_on_target",
        "winning_goal",
        "xg",
    ],
    "creation": [
        "assist_attempt_saved",
        "assist_blocked_shot",
        "assist_free_kick_won",
        "assist_handball_won",
        "assist_own_goal",
        "assist_pass_lost",
        "assist_penalty_won",
        "assist_post",
        "assists",
        "att_assist_openplay",
        "att_assist_setplay",
        "big_chances_created",
        "goal_assist_deadball",
        "goal_assist_intentional",
        "goal_assist_openplay",
        "goal_assist_setplay",
        "key_passes",
        "offtarget_att_assist",
        "ontarget_att_assist",
        "second_goal_assist",
        "shot_created",
    ],
    "passing": [
        "accurate_back_zone_pass",
        "accurate_chipped_pass",
        "accurate_corners_intobox",
        "accurate_cross_nocorner",
        "accurate_flick_on",
        "accurate_freekick_cross",
        "accurate_fwd_zone_pass",
        "accurate_layoffs",
        "accurate_pull_back",
        "accurate_throws",
        "back_pass",
        "backward_pass",
        "chipped_passes",
        "corners_taken",
        "crosses",
        "crosses18yard",
        "crosses18yardplus",
        "crosses_completed",
        "final_third_passes",
        "final_third_passes_completed",
        "flick_ons",
        "freekick_cross",
        "fwd_pass",
        "headed_passes",
        "launches",
        "launches_completed",
        "leftside_pass",
        "long_balls",
        "long_balls_completed",
        "long_pass_own_to_opp",
        "long_pass_own_to_opp_success",
        "open_play_pass",
        "passes",
        "passes_completed",
        "passes_left",
        "passes_pct",
        "passes_right",
        "put_through",
        "rightside_pass",
        "successful_open_play_pass",
        "successful_put_through",
        "through_balls",
        "through_balls_completed",
        "total_back_zone_pass",
        "total_corners_intobox",
        "total_cross_nocorner",
        "total_fwd_zone_pass",
        "total_layoffs",
        "total_pull_back",
        "total_throws",
    ],
    "defending": [
        "aerials_lost",
        "aerials_won",
        "attempted_tackle_foul",
        "ball_recoveries",
        "blocked_cross",
        "challenges_lost",
        "clearance_off_line",
        "clearances",
        "duels_lost",
        "duels_won",
        "effective_blocked_cross",
        "effective_clearance",
        "effective_head_clearance",
        "errors_leading_to_goal",
        "errors_leading_to_shot",
        "failed_to_block",
        "fifty_fifty",
        "head_clearance",
        "interception_won",
        "interceptions",
        "interceptions_in_box",
        "last_man_tackle",
        "lost_corners",
        "offside_provoked",
        "passes_blocked",
        "poss_won_att3rd",
        "poss_won_def3rd",
        "poss_won_mid3rd",
        "shots_blocked",
        "six_yard_block",
        "successful_fifty_fifty",
        "tackles",
        "tackles_won",
    ],
    "possession": [
        "carries",
        "dispossessed",
        "final_third_entries",
        "final_third_entries_open_play",
        "miscontrols",
        "overrun",
        "pen_area_entries",
        "pen_area_entries_open_play",
        "poss_lost_all",
        "poss_lost_ctrl",
        "progressive_carries",
        "shield_ball_oop",
        "successful_final_third_entries",
        "successful_final_third_entries_open_play",
        "successful_pen_area_entries",
        "successful_pen_area_entries_open_play",
        "take_ons",
        "take_ons_won",
        "times_tackled",
        "total_fastbreak",
        "touches",
        "touches_att_pen_area",
        "touches_final_third",
        "turnover",
        "won_corners",
    ],
    "discipline": [
        "dangerous_play",
        "foul_throw_in",
        "fouled",
        "fouled_final_third",
        "fouls",
        "hand_ball",
        "offsides",
        "own_goals",
        "penalties_conceded",
        "penalties_won",
        "red_cards",
        "rescinded_red_card",
        "second_yellows",
        "yellow_cards",
    ],
    "goalkeeping": [
        "attempts_conceded_ibox",
        "attempts_conceded_obox",
        "big_chance_saves",
        "clean_sheets",
        "cross_not_claimed",
        "dive_catch",
        "dive_save",
        "diving_save",
        "gk_smother",
        "goal_kicks",
        "goal_kicks_completed",
        "goals_conceded",
        "goals_conceded_ibox",
        "goals_conceded_obox",
        "high_claims",
        "high_claims_won",
        "keeper_pick_up",
        "keeper_sweeps",
        "keeper_sweeps_completed",
        "keeper_throws",
        "keeper_throws_completed",
        "own_goals_conceded",
        "penalties_faced",
        "penalties_saved",
        "penalty_goals_conceded",
        "punches",
        "saves",
        "saves_inside_box",
        "saves_outside_box",
        "six_second_violation",
        "stand_catch",
        "stand_save",
    ],
}
_LABELS = {
    "xg": "Expected goals (xG)",
    "npxg": "Non-penalty expected goals (npxG)",
    "passes_pct": "Pass completion",
    "touches_att_pen_area": "Attacking penalty area touches",
    "take_ons": "Take-ons attempted",
    "take_ons_won": "Take-ons won",
    "clean_sheets": "Clean sheets",
    "shots_on_target": "Shots on target",
    "games": "Appearances",
}


def _label(name: str) -> str:
    if name in _LABELS:
        return _LABELS[name]
    terms = {
        "att": "shot",
        "ibox": "inside box",
        "obox": "outside box",
        "hd": "headed",
        "rf": "right foot",
        "lf": "left foot",
        "sv": "saved",
        "fwd": "forward",
        "opp": "opposition",
        "poss": "possession",
        "intobox": "into box",
        "nocorner": "excluding corners",
        "pen": "penalty",
        "freekick": "free kick",
        "gk": "keeper",
        "openplay": "open play",
        "setplay": "set play",
        "setpiece": "set piece",
    }
    return " ".join(terms.get(part, part) for part in name.split("_")).capitalize()


def _player_stat(name: str, category: str) -> Stat:
    unit = {
        "minutes": "minutes",
        "xg": "goals",
        "npxg": "goals",
        "passes_pct": "%",
    }.get(name, "count")
    return Stat(
        name,
        _label(name),
        category,
        unit=unit,
        aggregation="ratio" if name == "passes_pct" else "sum",
        per_90=category != "playing_time"
        and name not in {"passes_pct", "clean_sheets"},
        positions=("GK",) if category == "goalkeeping" else POSITIONS,
    )


PLAYER_STATS = MappingProxyType(
    {
        name: _player_stat(name, category)
        for category, names in _GROUPS.items()
        for name in names
    }
)


CREATION_TYPES = ("live_pass", "dead_pass", "take_on", "shot", "foul", "defensive")
_EVENT_GROUPS = {
    "passing": [
        "event_passes",
        "event_passes_completed",
        "live_passes",
        "dead_passes",
        "pass_distance",
        "forward_pass_distance",
        "progressive_passes",
        "passes_into_final_third",
        "passes_into_box",
        "crosses_into_box",
        "switches",
        "throw_ins",
        "offside_passes",
        *(
            f"{band}_passes{suffix}"
            for band in ("short", "medium", "long")
            for suffix in ("", "_completed")
        ),
    ],
    "possession": [
        "passes_received",
        "progressive_passes_received",
        "inferred_carries",
        "carry_distance",
        "forward_carry_distance",
        "carries_into_final_third",
        "carries_into_box",
        "take_ons_tackled",
    ],
    "defending": [
        "tackles_defensive_third",
        "tackles_middle_third",
        "tackles_attacking_third",
        "dribblers_tackled",
    ],
    "shooting": ["non_penalty_shots", "non_penalty_shot_distance", "xgot"],
    "creation": [
        "assisted_shots",
        "xag",
        "sca",
        "gca",
        *(f"{tag}_{action}" for tag in ("sca", "gca") for action in CREATION_TYPES),
    ],
}


def _event_stat(name: str, category: str) -> Stat:
    labels = {
        "xag": "Expected assisted goals (xAG)",
        "xgot": "Expected goals on target (xGOT)",
        "sca": "Shot-creating actions",
        "gca": "Goal-creating actions",
    }
    label = labels.get(name, _label(name))
    if name.startswith(("sca_", "gca_")):
        label = f"{name[:3].upper()} · {_label(name[4:])}"
    return Stat(
        name,
        label,
        category,
        unit="m"
        if name.endswith("_distance")
        else "goals"
        if name in {"xgot", "xag"}
        else "count",
        estimated=category in {"creation", "possession"}
        or name in {"progressive_passes", "dribblers_tackled"},
    )


EVENT_STATS = MappingProxyType(
    {
        name: _event_stat(name, category)
        for category, names in _EVENT_GROUPS.items()
        for name in names
    }
)
STATS = MappingProxyType({**PLAYER_STATS, **EVENT_STATS})


def stat_names(
    *,
    category: str | None = None,
    source: Literal["player", "event"] | None = None,
    position: str | None = None,
    per_90: bool | None = None,
) -> list[str]:
    """Select stats by category, comparison role and eligibility for per-90 rates."""
    if position is not None and position not in POSITIONS:
        raise ValueError(f"Unknown position: {position}")
    if category is not None and category not in _GROUPS:
        raise ValueError(f"Unknown category: {category}")
    sources = {"player": PLAYER_STATS, "event": EVENT_STATS, None: STATS}
    if source not in sources:
        raise ValueError(f"Unknown source: {source}")
    return [
        s.name
        for s in sources[source].values()
        if (category is None or s.category == category)
        and (position is None or position in s.positions)
        and (per_90 is None or s.per_90 == per_90)
    ]

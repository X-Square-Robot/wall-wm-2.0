"""The RoboTwin task suites, as data rather than as a shell array.

The 50-task agilex suite is listed here so that anything that wants to run
the whole suite, or to know what "the whole suite" means -- including a person
checking whether a run covered everything -- has one place to read it.

The per-task step budget is not here on purpose: RoboTwin ships its own
``task_config/_eval_step_limit.yml`` and ``env.py::_official_step_limit``
reads it at run time, so copying those numbers would create a second source
that drifts. Note the counts differ -- this suite has 50 entries and that
table has 51 -- which is exactly the kind of thing a hardcoded copy hides.
"""

from __future__ import annotations

#: The agilex dual-arm suite, in its canonical run order.
AGILEX_SUITE = (
    "adjust_bottle",
    "beat_block_hammer",
    "blocks_ranking_rgb",
    "blocks_ranking_size",
    "click_alarmclock",
    "click_bell",
    "dump_bin_bigbin",
    "grab_roller",
    "handover_block",
    "handover_mic",
    "lift_pot",
    "move_can_pot",
    "move_playingcard_away",
    "move_stapler_pad",
    "hanging_mug",
    "open_laptop",
    "open_microwave",
    "pick_diverse_bottles",
    "pick_dual_bottles",
    "place_a2b_left",
    "place_a2b_right",
    "place_bread_basket",
    "place_bread_skillet",
    "place_can_basket",
    "place_cans_plasticbox",
    "place_container_plate",
    "place_dual_shoes",
    "place_empty_cup",
    "place_fan",
    "place_burger_fries",
    "place_mouse_pad",
    "place_object_basket",
    "place_object_scale",
    "place_object_stand",
    "place_phone_stand",
    "move_pillbottle_pad",
    "place_shoe",
    "press_stapler",
    "put_bottles_dustbin",
    "put_object_cabinet",
    "rotate_qrcode",
    "scan_object",
    "shake_bottle",
    "shake_bottle_horizontally",
    "stack_blocks_three",
    "stack_blocks_two",
    "stack_bowls_three",
    "stack_bowls_two",
    "stamp_seal",
    "turn_switch",
)

SUITES = {"agilex": AGILEX_SUITE}


def resolve_suite(name: str) -> tuple[str, ...]:
    """Every task in one named suite."""

    if name not in SUITES:
        raise ValueError(
            f"unknown RoboTwin suite {name!r}; known suites: {sorted(SUITES)}"
        )
    return SUITES[name]


__all__ = ["AGILEX_SUITE", "SUITES", "resolve_suite"]

"""F1: structured instruction_path (hq/lq tiers, multi-template, {robot4}) +
approach-A (templates are the ONLY source; no implicit fallback)."""
import json
import os

import pytest

from x2robot_dataset_v2.common.caption_utils import (
    load_event_instruction_info,
    validate_structured_instruction_path,
)
from x2robot_dataset_v2.filters.event_clip_filter import EventClipFilter
from x2robot_dataset_v2.processors.text.vg_text_processor import VGTextProcessor


class _Ep:
    def __init__(self, path, instruction=None):
        self.path = path
        self.instruction = instruction


def _write(base, rel, payload):
    p = os.path.join(base, rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as f:
        json.dump(payload, f)
    return p


def test_structured_hq_multi_template_covers_depths(tmp_path):
    base = str(tmp_path)
    cap = os.path.join(base, "cap")
    # 2-level episode: .../robot/topic/ep    -> robot_id=robot, topic_id=topic
    _write(cap, "robot/topic/instruction.json",
           {"ep": {"action_caption": {"0 9": "two-level"}}})
    # 3-level episode: .../r4/robot/topic/ep -> robot4=r4, robot_id=robot
    _write(cap, "r4/robot/topic/instruction.json",
           {"ep": {"action_caption": {"0 9": "three-level"}}})

    # most-specific (deepest) template first: earlier templates win on collision
    ip = {"hq": [cap + "/{robot4}/{robot_id}/{topic_id}/instruction.json",
                 cap + "/{robot_id}/{topic_id}/instruction.json"],
          "lq": []}

    ep2 = _Ep(os.path.join(base, "robot/topic/ep"))
    ep3 = _Ep(os.path.join(base, "r4/robot/topic/ep"))
    info2 = load_event_instruction_info(ep2, instruction_path=ip, hq_caption=True)
    assert info2["action_caption"]["0 9"] == "two-level"
    info3 = load_event_instruction_info(ep3, instruction_path=ip, hq_caption=True)
    assert info3["action_caption"]["0 9"] == "three-level"


def test_structured_lq_tier_separate(tmp_path):
    base = str(tmp_path)
    cap = os.path.join(base, "cap")
    _write(cap, "robot/topic/hq.json", {"ep": {"action_caption": {"0 9": "HQ"}}})
    _write(cap, "robot/topic/lq.json", {"ep": {"distribute": {"0 9": "LQ"}}})
    ip = {"hq": [cap + "/{robot_id}/{topic_id}/hq.json"],
          "lq": [cap + "/{robot_id}/{topic_id}/lq.json"]}
    ep = _Ep(os.path.join(base, "robot/topic/ep"))
    assert "action_caption" in load_event_instruction_info(ep, ip, hq_caption=True)
    assert "distribute" in load_event_instruction_info(ep, ip, hq_caption=False)


def test_structured_no_implicit_fallback_discards(tmp_path):
    # Approach A: HQ template misses, and there IS a topic-local instruction.json
    # next to the episode -- structured config must NOT read it -> None.
    base = str(tmp_path)
    ep_dir = os.path.join(base, "robot/topic/ep")
    os.makedirs(ep_dir)
    _write(os.path.join(base, "robot/topic"), "instruction.json",
           {"ep": {"instruction": "should-not-be-read"}})
    ep = _Ep(ep_dir, instruction="episode-level-should-not-be-read")
    ip = {"hq": [base + "/nonexistent/{topic_id}/instruction.json"], "lq": []}
    assert load_event_instruction_info(ep, ip, hq_caption=True) is None


def test_structured_lq_can_opt_in_topic_local(tmp_path):
    # Fallback is opt-in: put {topic_path}/instruction.json in the lq list.
    base = str(tmp_path)
    ep_dir = os.path.join(base, "robot/topic/ep")
    os.makedirs(ep_dir)
    _write(os.path.join(base, "robot/topic"), "instruction.json",
           {"ep": {"distribute": {"0 9": "topic-local"}}})
    ep = _Ep(ep_dir)
    ip = {"hq": [], "lq": ["{topic_path}/instruction.json"]}
    info = load_event_instruction_info(ep, ip, hq_caption=False)
    assert info["distribute"]["0 9"] == "topic-local"


def test_none_tier_merges_both(tmp_path):
    base = str(tmp_path)
    cap = os.path.join(base, "cap")
    _write(cap, "robot/topic/hq.json", {"ep": {"action_caption": {"0 9": "HQ"}}})
    _write(cap, "robot/topic/lq.json", {"ep": {"distribute": {"0 9": "LQ"}}})
    ip = {"hq": [cap + "/{robot_id}/{topic_id}/hq.json"],
          "lq": [cap + "/{robot_id}/{topic_id}/lq.json"]}
    ep = _Ep(os.path.join(base, "robot/topic/ep"))
    info = load_event_instruction_info(ep, ip, hq_caption=None)
    assert "action_caption" in info and "distribute" in info


@pytest.mark.parametrize(
    "instruction_path, error",
    [
        ({"HQ": ["/tmp/instruction.json"]}, "unknown tier keys"),
        ({"high": ["/tmp/instruction.json"]}, "unknown tier keys"),
        ({"hq": "/tmp/instruction.json"}, "must be a list"),
        ({"hq": ("/tmp/instruction.json",)}, "must be a list"),
        ({"hq": ["/tmp/instruction.json", 7]}, "templates must be strings"),
        ({}, "empty structured dict"),
    ],
)
def test_structured_instruction_path_rejects_malformed_config(
    instruction_path, error
):
    with pytest.raises(ValueError, match=error):
        validate_structured_instruction_path(instruction_path)


def test_consumers_validate_structured_instruction_path_eagerly():
    malformed = {"HQ": ["/tmp/instruction.json"]}
    with pytest.raises(ValueError, match="unknown tier keys"):
        EventClipFilter(instruction_path=malformed)
    with pytest.raises(ValueError, match="unknown tier keys"):
        VGTextProcessor(instruction_path=malformed)


def test_structured_miss_warns_for_each_episode(tmp_path, caplog):
    base = str(tmp_path)
    missing = base + "/missing/{topic_id}/instruction.json"
    ip = {"hq": [missing], "lq": []}
    episodes = [
        _Ep(os.path.join(base, "robot/topic/ep0")),
        _Ep(os.path.join(base, "robot/topic/ep1")),
    ]

    with caplog.at_level(
        "WARNING", logger="x2robot_dataset_v2.common.caption_utils"
    ):
        assert load_event_instruction_info(
            episodes[0], ip, hq_caption=True
        ) is None
        assert load_event_instruction_info(
            episodes[1], ip, hq_caption=True
        ) is None

    messages = [
        record.getMessage()
        for record in caplog.records
        if "no hq template matched episode" in record.getMessage()
    ]
    assert len(messages) == 2
    assert episodes[0].path in messages[0]
    assert episodes[1].path in messages[1]

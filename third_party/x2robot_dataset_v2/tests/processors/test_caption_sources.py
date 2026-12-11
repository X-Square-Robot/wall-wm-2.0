"""F2: config-driven caption_sources (first-win) + list augmentation e2e.

EventClipFilter with ``caption_sources`` slices on the first non-empty field
of the resolved tier (first-win), stamps that field + the tier flag; then
VGTextProcessor resolves the segment value -- a list value yields a uniformly
random paraphrase per (epoch, sample).
"""
import json
import os
import random

from x2robot_dataset_v2.common.episode import Episode
from x2robot_dataset_v2.filters.event_clip_filter import EventClipFilter
from x2robot_dataset_v2.processors.text.vg_text_processor import VGTextProcessor


def _topic_with_instruction(tmp_path, fields):
    """Create a topic dir with instruction.json keyed by episode basename."""
    topic = tmp_path / "topic"
    ep = topic / "ep0"
    ep.mkdir(parents=True)
    instr = {"ep0": fields}
    (topic / "instruction.json").write_text(json.dumps(instr), encoding="utf-8")
    return str(ep)


def _episode(path, n=800):
    return Episode(
        path=path, num_frames=n, st_frame=0, ed_frame=n, length=n,
        episode_type="domain_x", task_name="t", source_type="action",
        cam_mapping={}, no_static_frames=list(range(n)),
    )


PARAPHRASES = ["Right arm grabs the block", "The right arm picks up the block",
               "Right gripper grasps a block"]


def test_first_win_and_list_augmentation(tmp_path):
    ep_path = _topic_with_instruction(tmp_path, {
        # bounds -> list of paraphrases (augmentation)
        "action_caption_list": {"0 400": PARAPHRASES, "400 800": PARAPHRASES},
        # canonical single-string field (lower priority)
        "action_caption": {"0 400": "canonical A", "400 800": "canonical B"},
    })
    cs = {"hq": ["action_caption_list", "action_caption"], "lq": []}
    filt = EventClipFilter(min_clip_length=3, skip_interval=1,
                           hq_caption=True, caption_sources=cs)
    subs = filt.slice(_episode(ep_path))
    assert len(subs) == 2
    # first-win: sliced from the list field, tier stamped hq
    assert all(s.event_caption_source == "action_caption_list" for s in subs)
    assert all(s.hq_caption is True for s in subs)

    proc = VGTextProcessor()
    # list -> a paraphrase; deterministic per rng; covers all over many draws
    picks = set()
    for seed in range(30):
        out = proc.process(subs[0], rng=random.Random(seed))
        assert out["instruction_text"] in PARAPHRASES
        picks.add(out["instruction_text"])
    assert picks == set(PARAPHRASES)
    # same rng -> same pick (reproducible within epoch/sample)
    a = proc.process(subs[0], rng=random.Random(5))["instruction_text"]
    b = proc.process(subs[0], rng=random.Random(5))["instruction_text"]
    assert a == b


def test_first_win_falls_through_missing_field(tmp_path):
    # top-priority field absent -> falls to the next in the list
    ep_path = _topic_with_instruction(tmp_path, {
        "action_caption": {"0 400": "only canonical", "400 800": "second"},
    })
    cs = {"hq": ["action_caption_zh_list", "action_caption"], "lq": []}
    filt = EventClipFilter(min_clip_length=3, skip_interval=1,
                           hq_caption=True, caption_sources=cs)
    subs = filt.slice(_episode(ep_path))
    assert subs and all(s.event_caption_source == "action_caption" for s in subs)
    out = VGTextProcessor().process(subs[0], rng=random.Random(0))
    assert out["instruction_text"] == "only canonical"


def test_empty_tier_discards(tmp_path):
    # HQ configured but nothing matches, LQ empty, no instruction -> discard
    ep_path = _topic_with_instruction(tmp_path, {
        "some_other_field": {"0 400": "x"},
    })
    cs = {"hq": ["action_caption_list"], "lq": []}
    filt = EventClipFilter(min_clip_length=3, skip_interval=1,
                           hq_caption=True, caption_sources=cs)
    subs = filt.slice(_episode(ep_path))
    assert subs == []  # no HQ match, no LQ, no instruction -> dropped

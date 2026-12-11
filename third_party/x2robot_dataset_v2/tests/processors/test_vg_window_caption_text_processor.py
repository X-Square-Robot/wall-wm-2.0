"""vg_window_caption: the window's QC caption is the prompt; instruction is the fallback."""
import json, random
import pytest
from x2robot_dataset_v2.common.episode import Episode
from x2robot_dataset_v2.processors.text.base import TEXT_PROCESSOR_REGISTRY
from x2robot_dataset_v2.processors.text.vg_window_caption_text_processor import VGWindowCaptionTextProcessor


@pytest.fixture
def tree(tmp_path):
    topic = tmp_path / "data" / "10001" / "20260101-day-task"
    ep = topic / "20260101-day-task@MASTER_SLAVE_MODE@2026_01_01_00_00_00"
    ep.mkdir(parents=True)
    # topic-level instruction.json is keyed by episode name (the loader indexes it by ep_name)
    (topic / "instruction.json").write_text(json.dumps({ep.name: {"instruction": "Fold the towel."}}))
    cap = tmp_path / "caps" / "10001" / "20260101-day-task"
    cap.mkdir(parents=True)
    (cap / "instruction.json").write_text(json.dumps({ep.name: {
        "action_caption": {"0 100": "Left arm lifts the towel corner.", "100 200": "Both arms flip the towel."},
        "action_caption_aug": {"0 100": ["Left arm lifts the towel corner.", "The left gripper raises one corner of the towel."],
                               "100 200": ["Both arms flip the towel.", "The two arms turn the towel over."]},
    }}))
    return tmp_path, str(ep)


def _proc(tmp_path, sources):
    return VGWindowCaptionTextProcessor(
        instruction_path={"lq": ["{topic_path}/instruction.json"], "hq": ["{topic_path}/instruction.json"]},
        event_caption_path=[str(tmp_path / "caps" / "{robot_id}" / "{topic_id}" / "instruction.json")],
        event_caption_sources=sources, event_caption_horizon=64, event_caption_min_overlap=8,
    )


def _episode(path):
    return Episode(path=path, episode_type="domain_x", st_frame=0, ed_frame=200, num_frames=200, length=200, cam_mapping={"faceImg": "face_view"}, hq_caption=False)  # lq tier, like the recipes


def test_registered():
    assert TEXT_PROCESSOR_REGISTRY["vg_window_caption"] is VGWindowCaptionTextProcessor


def test_window_caption_is_the_prompt_and_instruction_is_the_fallback(tree):
    tmp_path, ep = tree
    proc = _proc(tmp_path, ["action_caption"])
    out = proc.process(_episode(ep), frame_idx=20, rng=random.Random(0), is_train=True)
    assert out["instruction_text"] == out["prefix_text"] == "Left arm lifts the towel corner." == out["event_caption"]
    assert out["caption_prompt_source"] == "window_caption"
    # a window past every caption segment falls back to the task instruction
    out = proc.process(_episode(ep), frame_idx=300, rng=random.Random(0), is_train=True)
    assert out["instruction_text"] == "Fold the towel." and out["event_caption"] == ""
    assert out["caption_prompt_source"] == "instruction"


def test_train_draws_paraphrases_eval_is_canonical(tree):
    tmp_path, ep = tree
    proc = _proc(tmp_path, ["action_caption_aug"])
    assert proc.eval_caption_sources == ("action_caption",)
    seen = {proc.process(_episode(ep), frame_idx=120, rng=random.Random(s), is_train=True)["instruction_text"] for s in range(20)}
    assert seen == {"Both arms flip the towel.", "The two arms turn the towel over."}
    ev = {proc.process(_episode(ep), frame_idx=120, rng=random.Random(s), is_train=False)["instruction_text"] for s in range(5)}
    assert ev == {"Both arms flip the towel."}


def test_requires_event_caption_path(tree):
    tmp_path, _ = tree
    with pytest.raises(ValueError, match="event_caption_path"):
        VGWindowCaptionTextProcessor(instruction_path={"lq": ["{topic_path}/instruction.json"], "hq": ["{topic_path}/instruction.json"]})

"""vg_event_task_caption: prompt = task instruction, event_caption = the event's own caption."""
import json, random
import pytest
from x2robot_dataset_v2.common.episode import Episode
from x2robot_dataset_v2.processors.text.base import TEXT_PROCESSOR_REGISTRY
from x2robot_dataset_v2.processors.text.vg_event_task_caption_text_processor import (
    VGEventTaskCaptionTextProcessor,
)

EP = "20260101-day-task@MASTER_SLAVE_MODE@2026_01_01_00_00_00"


@pytest.fixture
def tree(tmp_path):
    topic = tmp_path / "data" / "10001" / "20260101-day-task"
    ep = topic / EP
    ep.mkdir(parents=True)
    (topic / "instruction.json").write_text(json.dumps({EP: {
        "instruction": "Fold the towel.", "detailed_instruction": "Fold the blue towel in half twice."}}))
    cap = tmp_path / "caps" / "10001" / "20260101-day-task"
    cap.mkdir(parents=True)
    (cap / "instruction.json").write_text(json.dumps({EP: {
        "action_caption": {"0 100": "Left arm lifts the towel corner.", "100 200": "Both arms flip the towel."},
        "action_caption_aug": {"0 100": ["Left arm lifts the towel corner.", "The left gripper raises one corner of the towel."],
                               "100 200": ["Both arms flip the towel.", "The two arms turn the towel over."]},
    }}))
    return tmp_path, str(ep)


def _proc(tmp_path, **kw):
    qc = [str(tmp_path / "caps" / "{robot_id}" / "{topic_id}" / "instruction.json")]
    return VGEventTaskCaptionTextProcessor(
        instruction_path={"hq": qc, "lq": qc},
        task_instruction_path=["{topic_path}/instruction.json"],
        **kw,
    )


def _event(path, source="action_caption_aug", bounds=(100, 200), hq=True, **kw):
    return Episode(path=path, episode_type="domain_x", st_frame=0, ed_frame=200, num_frames=100,
                   length=200, cam_mapping={"faceImg": "face_view"}, hq_caption=hq,
                   event_bounds=list(bounds) if bounds else None, event_caption_source=source, **kw)


def test_registered():
    assert TEXT_PROCESSOR_REGISTRY["vg_event_task_caption"] is VGEventTaskCaptionTextProcessor


def test_prompt_is_the_task_instruction_caption_is_the_event(tree):
    tmp_path, ep = tree
    out = _proc(tmp_path).process(_event(ep), frame_idx=120, rng=random.Random(0), is_train=True)
    assert out["instruction_text"] == out["prefix_text"] == "Fold the towel."
    assert out["instruction_source"] == "task_file"
    assert out["event_caption"] in {"Both arms flip the towel.", "The two arms turn the towel over."}


def test_exact_bounds_win_over_containment(tree):
    tmp_path, ep = tree
    # frame 20 lies inside "0 100", but the sub-episode was sliced from "100 200"
    out = _proc(tmp_path).process(_event(ep, source="action_caption"), frame_idx=20, is_train=False)
    assert out["event_caption"] == "Both arms flip the towel."


def test_train_draws_paraphrases_eval_is_canonical(tree):
    tmp_path, ep = tree
    proc = _proc(tmp_path)
    seen = {proc.process(_event(ep), frame_idx=120, rng=random.Random(s), is_train=True)["event_caption"] for s in range(20)}
    assert seen == {"Both arms flip the towel.", "The two arms turn the towel over."}
    ev = {proc.process(_event(ep), frame_idx=120, rng=random.Random(s), is_train=False)["event_caption"] for s in range(5)}
    assert ev == {"Both arms flip the towel."}


def test_no_event_match_is_empty_never_the_instruction(tree):
    tmp_path, ep = tree
    out = _proc(tmp_path).process(_event(ep, bounds=(300, 400)), frame_idx=350, is_train=False)
    assert out["event_caption"] == "" and out["instruction_text"] == "Fold the towel."
    out = _proc(tmp_path).process(_event(ep, source=None, bounds=None), frame_idx=0, is_train=False)
    assert out["event_caption"] == ""


def test_instruction_fields_order_and_fallbacks(tree, tmp_path):
    root, ep = tree
    out = _proc(root, task_instruction_fields=["detailed_instruction", "instruction"]).process(_event(ep), is_train=False)
    assert out["instruction_text"] == "Fold the blue towel in half twice."
    # no instruction file: episode.instruction, then a wordy task_name, then nothing
    other = tmp_path / "data" / "10002" / "t2" / "ep2"
    other.mkdir(parents=True)
    p = _proc(root)
    assert p.process(_event(str(other), instruction="Stack the cups"), is_train=False)["instruction_source"] == "episode"
    out = p.process(_event(str(other), task_name="cut-cucumber_slices"), is_train=False)
    assert (out["instruction_text"], out["instruction_source"]) == ("cut cucumber slices", "task_name")
    for tn in ("domain_r/SYNTH01", "520"):
        out = p.process(_event(str(other), task_name=tn), is_train=False)
        assert (out["instruction_text"], out["instruction_source"]) == ("", "none")
    out = _proc(root, task_name_fallback=False).process(_event(str(other), task_name="cut-cucumber"), is_train=False)
    assert out["instruction_source"] == "none"


def test_cfg_drops_the_prompt_only(tree):
    tmp_path, ep = tree
    out = _proc(tmp_path, enable_cfg=True, cfg_fixed_ratio=1.0).process(_event(ep), rng=random.Random(0), is_train=True)
    assert out["instruction_text"] == "" and out["instruction_source"] == "cfg_dropped"
    assert out["event_caption"] in {"Both arms flip the towel.", "The two arms turn the towel over."}


def test_requires_task_instruction_path(tree):
    tmp_path, _ = tree
    with pytest.raises(ValueError, match="task_instruction_path"):
        VGEventTaskCaptionTextProcessor(instruction_path={"hq": ["x"], "lq": ["x"]})

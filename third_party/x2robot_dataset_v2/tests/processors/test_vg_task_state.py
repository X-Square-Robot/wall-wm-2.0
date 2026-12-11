import dataclasses
import random

import pytest

from x2robot_dataset_v2.common.episode import Episode
from x2robot_dataset_v2.common.task_state import event_timeline, state_labels, chunk_endpoint
from x2robot_dataset_v2.processors.text.vg_task_state_text_processor import VGTaskStateTextProcessor
from x2robot_dataset_v2.strategies.task_state_window import TaskStateWindowStrategy


def ep(**kw):
    return Episode(path="/data/10001/task/episode", num_frames=200, st_frame=0, ed_frame=200,
                   length=200, episode_type="domain_x", instruction="Put the cup away", **kw)


def test_labels_are_weak_phase_not_completion():
    timeline = [(0, 100, "pick"), (100, 200, "place")]
    assert state_labels(timeline, 75, 107) == {"phase": 2, "boundary": 1,
                                            "current_caption": "pick", "next_caption": "place"}
    assert state_labels(timeline, 20, 52)["boundary"] == 0
    assert state_labels(timeline, 190, None)["boundary"] == -100
    assert state_labels([(0, 100, "pick"), (110, 200, "place")], 90, 122)["boundary"] == -100


def test_timeline_does_not_mix_granularities_or_overlap():
    info = {"action_caption": {"0 100": "pick", "50 120": "place"},
            "segment_caption": {"0 150": "move", "150 200": "move"}}
    assert event_timeline(info) == [(0, 200, "move")]


def test_boundary_horizon_uses_filtered_action_indices():
    episode = ep(no_static_frames=list(range(0, 200, 2)))
    assert chunk_endpoint(episode, 20, 32) == 84
    assert chunk_endpoint(episode, 180, 32) is None


def test_processor_keeps_targets_out_of_instruction():
    p = VGTaskStateTextProcessor(instruction_path={"hq": ["/missing"], "lq": ["/missing"]},
                                task_instruction_path=["/missing"], enable_cfg=False)
    p._qc_info = lambda episode: {"action_caption": {"0 100": "pick", "100 200": "place"}}
    data = p({"_episode": ep(), "frame_idx": 75, "_is_train": False})
    assert data["prefix_text"] == "Put the cup away"
    assert data["task_state_boundary"] == 1 and data["event_caption"] == "pick"
    assert data["task_state_next_caption"] == "place"


def strategy(fraction):
    return TaskStateWindowStrategy(action_horizon=128, obs_horizon=1, params=dict(history_length=64,
        history_interval=2, future_length=64, future_interval=2, chunk_size=32, max_chunks=4,
        history_units="raw", boundary_fraction=fraction,
        state_instruction_path={"hq": ["/missing"], "lq": ["/missing"]}))


def test_boundary_sampler_is_deterministic_and_crosses_real_boundary():
    s = strategy(1)
    episode = ep()
    s._timelines[(episode.path, episode.hq_caption)] = [(0, 100, "pick"), (100, 200, "place")]
    a = s.prepare_sample({"_episode": episode, "_rng": random.Random(7)})
    b = s.prepare_sample({"_episode": episode, "_rng": random.Random(7)})
    assert a["_frame_local_idx"] == b["_frame_local_idx"]
    assert 68 <= a["_frame_local_idx"] <= 99
    with pytest.raises(ValueError, match="whole episodes"):
        s.prepare_sample({"_episode": dataclasses.replace(episode, event_bounds=[0, 100])})


def test_missing_annotations_are_masked_not_fake_negatives():
    assert state_labels([], 10, 42)["phase"] == -100
    assert state_labels([], 10, 42)["boundary"] == -100

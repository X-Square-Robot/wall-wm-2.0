"""event_chunk_window: a chunk-aligned sparse_history_window over one event."""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import replace

import numpy as np
import pytest

from x2robot_dataset_v2.common.episode import Episode
from x2robot_dataset_v2.strategies import STRATEGY_REGISTRY, WindowStrategy
from x2robot_dataset_v2.strategies.event_chunk_window import EventChunkWindowStrategy

CHUNK, MAX_CHUNKS, STRIDE = 16, 4, 4
WINDOW = {
    "type": "event_chunk_window",
    "params": {
        "chunk_size": CHUNK,
        "max_chunks": MAX_CHUNKS,
        "history_length": 16,
        "history_interval": STRIDE,
        "future_length": 16,
        "future_interval": STRIDE,
        "history_units": "raw",
        "pin_episode_first_frame": False,
    },
}


def _strategy(action_horizon: int = CHUNK * MAX_CHUNKS, **params) -> EventChunkWindowStrategy:
    cfg = {"type": "event_chunk_window", "params": {**WINDOW["params"], **params}}
    cls = STRATEGY_REGISTRY[cfg["type"]]
    return cls(params=cfg["params"], action_horizon=action_horizon, obs_horizon=1)


def _event(start: int, end: int, *, ed: int = 1000) -> Episode:
    """A sub-episode the event_clip filter would emit for event [start, end)."""
    frames = list(range(start, end))
    return Episode(
        path="/ep",
        num_frames=len(frames),
        st_frame=0,
        ed_frame=ed,
        length=ed,
        episode_type="domain_x",
        cam_mapping={"face_view": "faceImg"},
        no_static_frames=frames,
        iter_st=0,
        iter_ed=None,
        event_bounds=[start, end],
        event_caption_source="action_caption_aug",
    )


def _sample(ep: Episode, seed: int = 0, is_train: bool = True) -> dict:
    return {"_episode": ep, "_rng": random.Random(seed), "_is_train": is_train,
            "_frame_local_idx": 0}


def test_registered_single_anchor_and_margins():
    assert STRATEGY_REGISTRY["event_chunk_window"] is EventChunkWindowStrategy
    s = _strategy()
    assert s.single_anchor is True
    assert s.required_margins == (0, CHUNK)   # one full real chunk after the anchor
    assert s.left_margin == 0 and s.right_margin == CHUNK


def test_geometry_is_validated():
    with pytest.raises(ValueError, match="action_horizon must equal"):
        _strategy(action_horizon=48)
    with pytest.raises(ValueError, match="future_length"):
        _strategy(future_length=8)
    with pytest.raises(ValueError, match="frame_align_to"):
        EventChunkWindowStrategy(
            params=WINDOW["params"], post_process={"frame_align_to": 4},
            action_horizon=CHUNK * MAX_CHUNKS,
        )


@pytest.mark.parametrize(
    "length, grid",
    [(16, 0), (17, 1), (32, 1), (33, 2), (64, 3), (65, 4), (200, 12)],
)
def test_grid_anchor_count(length, grid):
    s = _strategy()
    assert s.num_grid_anchors(_event(100, 100 + length)) == grid


@pytest.mark.parametrize(
    "length, local, chunks",
    [(17, 0, 1), (40, 0, 3), (40, 16, 2), (64, 32, 2), (200, 0, 4), (200, 176, 2)],
)
def test_real_chunks_of_a_window(length, local, chunks):
    s = _strategy()
    assert s.num_real_chunks(_event(100, 100 + length), local) == chunks


def test_prepare_sample_draws_on_the_chunk_grid():
    s = _strategy()
    ep = _event(300, 300 + 200)       # 12 grid anchors
    seen = Counter()
    for seed in range(600):
        out = s.prepare_sample(_sample(ep, seed))
        local = out["_frame_local_idx"]
        assert local % CHUNK == 0
        assert local // CHUNK < 12
        assert 1 <= s.num_real_chunks(ep, local) <= MAX_CHUNKS
        seen[local // CHUNK] += 1
    assert set(seen) == set(range(12))          # every grid point is reachable
    assert max(seen.values()) < 4 * min(seen.values())   # and roughly uniform


def test_prepare_sample_is_deterministic_per_rng():
    s = _strategy()
    ep = _event(0, 100)
    a = s.prepare_sample(_sample(ep, 7))["_frame_local_idx"]
    b = s.prepare_sample(_sample(ep, 7))["_frame_local_idx"]
    assert a == b


def test_prepare_sample_refuses_short_events_and_shifted_anchors():
    s = _strategy()
    with pytest.raises(ValueError, match="fewer than"):
        s.prepare_sample(_sample(_event(0, 16)))
    with pytest.raises(ValueError, match="iter_st"):
        s.prepare_sample(_sample(replace(_event(0, 100), iter_st=3)))


def test_window_frames_stop_at_the_event_end():
    """Video future frames past the event are the last event frame repeated;
    the anchor's history looks back into the parent episode (raw units)."""
    s = _strategy()
    ep = _event(300, 300 + 40)          # 40 frames: anchors 0 and 16
    anchor = ep.no_static_frames[16]    # frame 316: 23 real future steps -> 2 chunks
    res = s.compute(ep, anchor)
    fut = res["future_indices"]
    assert len(fut) == 16 and res["current_index"] == 316
    # stride 4 over the event's frames, clamped at the last one (339)
    assert fut[:5].tolist() == [320, 324, 328, 332, 336]
    assert fut[5:].tolist() == [339] * 11
    hist = res["history_indices"]
    assert len(hist) == 16 and hist[-1] == 312 and hist[0] == 316 - 16 * STRIDE
    assert res["history_valid_mask"].all()


def test_from_config_round_trip():
    class _W:  # the WindowConfig fields from_config reads
        action_horizon = CHUNK * MAX_CHUNKS
        action_horizon_ar = 0
        obs_horizon = 1
        left_padding = True
        right_padding = True

    s = WindowStrategy.from_config(WINDOW, _W())
    assert isinstance(s, EventChunkWindowStrategy)
    assert s.chunk_size == CHUNK and s.max_chunks == MAX_CHUNKS
    assert np.array_equal(
        s.compute(_event(0, 100), 0)["history_valid_mask"], np.zeros(16, dtype=bool)
    )

"""event_chunk_window declares min_episode_frames; the streaming probe gates on it."""
import json

from x2robot_dataset_v2.streaming.probe import X2EpisodeProbe
from x2robot_dataset_v2.strategies import STRATEGY_REGISTRY

CHUNK, MAX_CHUNKS = 32, 4
EVENT_WINDOW = {
    "type": "event_chunk_window", "obs_horizon": 1, "action_horizon": CHUNK * MAX_CHUNKS,
    "params": {"chunk_size": CHUNK, "max_chunks": MAX_CHUNKS, "history_length": 64,
               "history_interval": 2, "future_length": 64, "future_interval": 2,
               "history_units": "raw", "pin_episode_first_frame": False},
}
DATA_CONFIG = {"window": EVENT_WINDOW}   # discovery's action_horizon = 128


def _ep(tmp_path, total, name="ep_0"):
    d = tmp_path / name
    d.mkdir(parents=True)
    (d / "faceImg.mp4").write_bytes(b"x" * 100)
    (d / f"{name}.json").write_text(json.dumps({"total": total}))
    return str(d)


def _probe(**kw):
    return X2EpisodeProbe(task_name_fn=lambda ep: "pick", cam_mapping={"faceImg": "face_view"},
                          data_config=DATA_CONFIG, **kw)


def test_strategy_declares_one_chunk_plus_anchor():
    s = STRATEGY_REGISTRY["event_chunk_window"](
        params=EVENT_WINDOW["params"], action_horizon=CHUNK * MAX_CHUNKS, obs_horizon=1)
    assert s.min_episode_frames == CHUNK + 1


def test_event_mode_keeps_episodes_shorter_than_the_horizon(tmp_path):
    probe = _probe(anchor_mode="event", window_cfg=EVENT_WINDOW)
    assert probe._length_gate() == CHUNK
    # 64 frames < action_horizon 128, but holds one whole chunk: kept
    assert not probe(0, _ep(tmp_path, 64)).rejected
    # exactly chunk + 1 frames is the shortest usable episode
    assert not probe(0, _ep(tmp_path, CHUNK + 1, name="ep_1")).rejected
    assert probe(0, _ep(tmp_path, CHUNK, name="ep_2")).rejected


def test_frame_mode_keeps_the_horizon_rule(tmp_path):
    probe = _probe()
    assert probe._length_gate() == CHUNK * MAX_CHUNKS
    assert probe(0, _ep(tmp_path, 64)).rejected
    assert not probe(0, _ep(tmp_path, 129, name="ep_1")).rejected


def test_event_strategy_without_declaration_keeps_the_horizon_rule(tmp_path):
    window = {"type": "event_window", "obs_horizon": 1, "action_horizon": 128,
              "params": {"min_clip_length": 5, "max_clip_length": 61, "skip_interval": 2}}
    probe = _probe(anchor_mode="event", window_cfg=window)
    assert not hasattr(probe._event_strategy(), "min_episode_frames")
    assert probe._length_gate() == 128
    assert probe(0, _ep(tmp_path, 64)).rejected

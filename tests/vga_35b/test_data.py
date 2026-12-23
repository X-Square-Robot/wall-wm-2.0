"""VGA-35B event manifest backend on synthetic clips and manifests."""

import json
import random
from fractions import Fraction
from types import SimpleNamespace

import av
import numpy as np
import pytest
import torch

pytest.importorskip("torchvision")
pytest.importorskip("wm_infer.models.vga_35b")

from wall_x.data.backends.vga_35b.build import VGA35BEventDataset, build
from wall_x.data.backends.vga_35b.config import VGA35BEventsDataConfig, _default_layouts
from wall_x.data.backends.vga_35b.events import (
    FrameDecoder,
    action_slots,
    compose_mosaic,
    ee_relative,
    event_tokens,
    load_action_stats,
    sample_clip,
    draw_text,
)
from wm_infer.models.vga_35b.packing import latents_of, legal_frames

H, W = 48, 64
VIEWS = (("face_view", "faceImg"), ("left_wrist_view", "leftImg"), ("right_wrist_view", "rightImg"))
LEGAL_FRAMES = [13, 17, 18, 22, 26, 30, 34, 35, 39, 43, 47, 51, 52, 56, 60, 64, 68, 69, 73, 77, 81, 85, 86, 90,
                94, 98, 102, 103, 107, 111, 115, 119, 120, 124, 128, 132, 136, 137, 141, 145, 149, 153, 154, 158]
EMBODIMENT = "embodiment_0"


def _write_mp4(path, frames, pts=None):
    container = av.open(str(path), "w")
    stream = container.add_stream("mpeg4", rate=10)
    stream.width, stream.height, stream.pix_fmt = W, H, "yuv420p"
    if pts is not None:
        stream.time_base = Fraction(1, 1000)
        stream.codec_context.time_base = Fraction(1, 1000)
    for i, arr in enumerate(frames):
        frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
        if pts is not None:
            frame.pts, frame.time_base = pts[i], Fraction(1, 1000)
        for packet in stream.encode(frame):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()


def _episode(root, n_frames, rng):
    for _, raw in VIEWS:
        frames = rng.integers(0, 255, size=(n_frames, H, W, 3), dtype=np.uint8)
        _write_mp4(root / f"{raw}.mp4", frames)
    arrays = {
        "master_left_pos": rng.normal(0, 0.05, (n_frames, 3)),
        "master_left_euler": rng.normal(0, 0.1, (n_frames, 3)),
        "master_left_gripper": rng.uniform(0, 1.0, n_frames),
        "master_right_pos": rng.normal(0, 0.05, (n_frames, 3)),
        "master_right_euler": rng.normal(0, 0.1, (n_frames, 3)),
        "master_right_gripper": rng.uniform(0, 1.0, n_frames),
        "follow_left_pos": rng.normal(0, 0.05, (n_frames, 3)),
        "follow_left_euler": rng.normal(0, 0.1, (n_frames, 3)),
        "follow_right_pos": rng.normal(0, 0.05, (n_frames, 3)),
        "follow_right_euler": rng.normal(0, 0.1, (n_frames, 3)),
    }
    np.savez(root / "actions.npz", **arrays)


def _manifest(path, root, bounds, stage_b):
    rows = []
    for uid, (s, e) in enumerate(bounds):
        row = {
            "uid": f"ep/{uid}",
            "group": "segment_caption",
            "topic": "topic_a",
            "episode_type": "real_robot",
            "cameras": [{"raw": raw, "view": view, "video": f"{raw}.mp4"} for view, raw in VIEWS],
            "kept_frames": list(range(s, e)),
            "event_bounds": [s, e],
            "skip": 2,
            "av_sync_lag": 0,
            "text_pool": [f"the robot grasps block {uid}", f"paraphrase {uid}"],
            "text_tokens": 128 + 32 * uid,
        }
        if stage_b:
            row.update(
                embodiment=EMBODIMENT,
                actions="actions.npz",
                gripper_range={"left": [0.0, 1.0], "right": [0.0, 1.0]},
            )
        rows.append(row)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def _stats(path):
    slots = 314
    lo = [-1.0] * 9 + [0.0] + [-1.0] * 9 + [0.0]
    de = [2.0] * 9 + [1.0] + [2.0] * 9 + [1.0]
    group = {
        "min": [lo for _ in range(slots)],
        "delta": [de for _ in range(slots)],
    }
    table = {"slots": slots, "embodiments": {EMBODIMENT: dict(group, id=0)}}
    path.write_text(json.dumps(table))


def _cfg(tmp_path, stage, *, world_steps=3, stage_b=False, max_events=16):
    root = tmp_path / "data"
    root.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    if not (root / "actions.npz").exists():
        _episode(root, 120, rng)
    manifest = tmp_path / "events.jsonl"
    _manifest(manifest, root, [(0, 60), (10, 100), (5, 30), (20, 110)], stage_b)
    data = VGA35BEventsDataConfig(
        sources=[{"manifest": str(manifest), "weight": 1.0}],
        video_root=str(root),
        max_events_per_pack=max_events,
        slot_stats=str(tmp_path / "stats.json") if stage_b else "",
    )
    if stage_b:
        _stats(tmp_path / "stats.json")
    return SimpleNamespace(
        model=SimpleNamespace(stage=stage),
        data=data,
        hyperparams=SimpleNamespace(seed=0, scheduler=SimpleNamespace(num_training_steps=world_steps),
                                    gradient_accumulation_steps=1),
    )


def test_legal_frame_lengths_match_table():
    legal = [f for f in range(13, 159) if legal_frames(f) == f]
    assert legal == LEGAL_FRAMES
    assert [latents_of(f) for f in legal] == list(range(4, 48))
    for n in range(1, 159):
        assert 0 <= legal_frames(n) - n <= 3 and legal_frames(legal_frames(n)) == legal_frames(n)


def test_sample_clip_pads_to_legal_length_and_crops_long_events():
    kept = list(range(0, 400))
    rng = random.Random(0)
    indices, n_real, cropped, blank_p = sample_clip((0, 30), kept, rng, skip=2, min_frames=13,
                                                   max_frames=158, lag=0)
    assert indices[:n_real] == list(range(0, 30, 2))
    assert len(indices) == 17 and n_real == 15 and not cropped and blank_p == 0.0
    assert indices[n_real:] == [28] * 2
    indices, n_real, cropped, blank_p = sample_clip((0, 400), kept, rng, skip=2, min_frames=13,
                                                   max_frames=158, lag=0)
    assert cropped and len(indices) == 158 and n_real == 158 and 0.0 < blank_p <= 1.0
    assert all(b - a == 2 for a, b in zip(indices, indices[1:]))


def test_negative_lag_drops_leading_frames():
    kept = list(range(0, 60))
    indices, n_real, _, _ = sample_clip((0, 60), kept, random.Random(0), skip=2, min_frames=13,
                                        max_frames=158, lag=-1)
    assert indices[0] == 2 and n_real == 29 and len(indices) == 30


def test_blank_only_for_cropped_events():
    pool = ["a", "b", "c"]
    assert draw_text(pool, random.Random(1), cropped=False, blank_p=1.0) in pool
    assert draw_text(pool, random.Random(1), cropped=True, blank_p=1.0) == ""


def test_event_tokens_matches_packing_formula():
    assert event_tokens(13, 1024) == 1024 + 288 * (1 + 4) + 2 * round(13 / 24 * 40)
    assert event_tokens(158, 1024) == 1024 + 288 * 48 + 2 * round(158 / 24 * 40)


def test_av_frame_index_follows_presentation_order(tmp_path):
    path = str(tmp_path / "uneven.mp4")
    _write_mp4(path, [np.full((H, W, 3), 30 + 20 * i, np.uint8) for i in range(8)],
               pts=(0, 3, 4, 40, 41, 300, 301, 302))
    decoder = FrameDecoder(backend="av")
    frames = decoder.decode_frames(path, [5, 0, 7, 7, 2])
    assert [round((float(f.mean()) - 30) / 20) for f in frames] == [5, 0, 7, 7, 2]
    # A short tail overrun repeats the last frame; a long one is an error.
    frames = decoder.decode_frames(path, [6, 8, 9])
    assert [round((float(f.mean()) - 30) / 20) for f in frames] == [6, 7, 7]
    with pytest.raises(ValueError, match="out of range"):
        decoder.decode_frames(path, [7 + 13])


def test_action_stats_need_positive_delta(tmp_path):
    _stats(tmp_path / "stats.json")
    assert load_action_stats(tmp_path / "stats.json")[EMBODIMENT]["delta"].shape == (314, 20)
    table = json.loads((tmp_path / "stats.json").read_text())
    table["embodiments"][EMBODIMENT]["delta"][3][4] = 0.0
    (tmp_path / "stats.json").write_text(json.dumps(table))
    with pytest.raises(ValueError, match="delta"):
        load_action_stats(tmp_path / "stats.json")


def test_mosaic_places_views_in_tiles():
    layouts = _default_layouts()
    views = {
        "face_view": np.full((2, 30, 40, 3), 10, np.uint8),
        "left_wrist_view": np.full((2, 20, 20, 3), 200, np.uint8),
        "right_wrist_view": np.full((2, 20, 20, 3), 90, np.uint8),
    }
    canvas = compose_mosaic(views, layouts["triple_main_top"])
    assert tuple(canvas.shape) == (2, 576, 512, 3)
    assert canvas[0, 10, 10, 0].item() == 10 and canvas[1, 500, 100, 0].item() == 200
    assert canvas[0, 500, 400, 0].item() == 90
    single = compose_mosaic({"face_view": views["face_view"]}, layouts["single_face"])
    assert tuple(single.shape) == (2, 384, 512, 3)


def test_ee_relative_identity_pose_gives_zero_offset():
    p = np.array([[0.1, 0.2, 0.3]])
    R = np.eye(3)[None]
    dp, dR = ee_relative(p[0], np.eye(3), p, R)
    assert np.allclose(dp, 0.0) and np.allclose(dR, np.eye(3)[None])


def test_ee_relative_rotated_anchor():
    R_a = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])  # 90 degrees about z
    p_a = np.array([1.0, 2.0, 3.0])
    p = np.array([[2.0, 2.0, 3.0], [1.0, 3.0, 3.0]])
    dp, dR = ee_relative(p_a, R_a, p, np.stack([np.eye(3), R_a]))
    assert np.allclose(dp, [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0]])
    assert np.allclose(dR, np.stack([R_a.T, np.eye(3)]))


def test_stage_b_slots_have_expected_shape_and_hold_tail(tmp_path):
    rng = np.random.default_rng(3)
    arrays = {}
    for hand in ("left", "right"):
        arrays[f"master_{hand}_pos"] = rng.normal(0, 0.05, (120, 3))
        arrays[f"master_{hand}_euler"] = rng.normal(0, 0.1, (120, 3))
        arrays[f"master_{hand}_gripper"] = rng.uniform(0, 1.0, 120)
        arrays[f"follow_{hand}_pos"] = rng.normal(0, 0.05, (120, 3))
        arrays[f"follow_{hand}_euler"] = rng.normal(0, 0.1, (120, 3))
    stats = {name: {"min": -np.ones((314, 20)), "delta": 2 * np.ones((314, 20))} for name in ("a",)}
    row = {"skip": 2, "av_sync_lag": 0, "gripper_range": {"left": [0.0, 1.0], "right": [0.0, 1.0]}}
    kept = list(range(0, 120))
    clip = list(range(0, 30, 2)) + [28, 28]
    values, valid = action_slots(row, clip, 15, kept, arrays, stats["a"])
    assert values.shape == (32, 20) and values.dtype == np.float32 and valid.all()
    assert np.allclose(values[28:], values[27])
    assert np.all(np.abs(values[:, [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18]]) <= 1.0)
    assert np.all(np.abs(values[:, [9, 19]]) <= 1.0)
    assert action_slots(dict(row, av_sync_lag=100), clip, 15, kept, arrays, stats["a"]) is None
    with pytest.raises(ValueError, match="skip 2"):
        action_slots(dict(row, skip=1), clip, 15, kept, arrays, stats["a"])


def test_build_stage_a_batches_and_contract(tmp_path):
    cfg = _cfg(tmp_path, "video_lora", world_steps=3)
    _, loader, steps = build(cfg, rank=0, world_size=2)
    assert steps == 3 and len(loader) == 3
    batches = list(loader)
    assert len(batches) == 3
    for batch in batches:
        assert batch["_batch_sample_count"] == 1
        events = batch["events"]
        assert 1 <= len(events) <= 16
        for ev in events:
            frames = ev["video"].shape[0]
            assert legal_frames(frames) == frames and tuple(ev["video"].shape[1:]) == (576, 512, 3)
            assert ev["video"].dtype == torch.uint8
            assert ev["layout"] == "triple_main_top"
            assert ev["identity"]["frame_indices"][0] == ev["identity"]["event_bounds"][0]
            assert ev["actions"] is None
            assert ev["camera_raw_names"] == ["faceImg", "leftImg", "rightImg"]


def test_build_stage_b_actions(tmp_path):
    cfg = _cfg(tmp_path, "action_expert", world_steps=1, stage_b=True)
    _, loader, _ = build(cfg, rank=0, world_size=1)
    (batch,) = list(loader)
    assert batch["events"]
    for ev in batch["events"]:
        act = ev["actions"]
        frames = ev["video"].shape[0]
        assert tuple(act["values"].shape) == (2 * (frames - 1), 20)
        assert act["valid"].dtype == torch.bool and act["embodiment"] == 0
        assert torch.all(act["dof_mask"] == 1)


def test_dataset_state_resumes_the_pack_stream(tmp_path):
    cfg = _cfg(tmp_path, "video_lora", world_steps=4)
    dataset, loader, _ = build(cfg, rank=1, world_size=2)
    first = list(loader)
    assert len(first) == 4
    dataset.advance(2)
    state = dataset.dataset_state_dict()
    assert state["train_sampler"]["consumed"] == 2
    _, resumed_loader, steps = build(cfg, rank=1, world_size=2, dataset_state=state)
    resumed = list(resumed_loader)
    assert steps == 2 and len(resumed) == 2
    for a, b in zip(first[2:], resumed):
        assert [e["identity"]["uid"] for e in a["events"]] == [e["identity"]["uid"] for e in b["events"]]
        assert [e["text"] for e in a["events"]] == [e["text"] for e in b["events"]]
    with pytest.raises(ValueError, match="same world size"):
        VGA35BEventDataset(cfg, rank=0, world_size=4, dataset_state=state)


def test_threaded_prefetch_keeps_pack_order(tmp_path):
    cfg = _cfg(tmp_path, "video_lora", world_steps=3)
    _, sequential, _ = build(cfg, rank=0, world_size=1)
    expected = [[e["identity"]["uid"] for e in b["events"]] for b in sequential]
    cfg.data.num_workers = 2
    _, threaded, _ = build(cfg, rank=0, world_size=1)
    got = [[e["identity"]["uid"] for e in b["events"]] for b in threaded]
    assert got == expected and len(got) == 3

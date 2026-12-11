import json
import random
from dataclasses import replace
import numpy as np
import pytest

from x2robot_dataset_v2.common.episode import Episode
from x2robot_dataset_v2.common.video_only_discovery import caption_admits, discover_video
from x2robot_dataset_v2.filters.static_window_filter import StaticWindowFilter
from x2robot_dataset_v2.processors.text.vg_mixed_caption_text_processor import VGMixedCaptionTextProcessor
from x2robot_dataset_v2.processors.vision.motion_required_views import motion_pairs
from x2robot_dataset_v2.strategies.mixed_caption_window import MixedCaptionWindowStrategy


def episode(**kwargs):
    return replace(Episode(path='/missing/ep', num_frames=400, st_frame=0, ed_frame=400,
                           length=400, episode_type='domain_x'), **kwargs)


def strategy():
    return MixedCaptionWindowStrategy(action_horizon=128, right_padding=False,
        params=dict(chunk_size=32, max_chunks=4, future_length=64, future_interval=2,
                    history_length=64, history_interval=2, history_units='raw', anchors_per_episode=8))


def test_no_caption_window_and_dense_axis():
    s, ep = strategy(), episode(scene_change_frames=[200])
    for seed in range(20):
        a = s.prepare_sample(dict(_episode=ep, _rng=random.Random(seed)))['_frame_local_idx']
        assert a + 128 < 400 and not a < 200 <= a + 128
    with pytest.raises(ValueError, match='uncompressed'):
        s._anchor_ranges(replace(ep, no_static_frames=list(range(0, 400, 2))))


def test_static_window_filters_anchors_without_removing_timestamps(monkeypatch):
    filt = StaticWindowFilter(keep_tail_ratio=0)
    monkeypatch.setattr(filt, '_compute', lambda *args: ([0, 150, 160, 170, 180], []))
    ep = filt.slice_data(episode())[0]
    assert ep.no_static_frames is None and ep.num_frames == 400
    assert filt.apply_data(ep) is None
    ranges = strategy()._anchor_ranges(ep)
    for lo, hi in ranges:
        for anchor in range(lo, hi+1):
            assert sum(anchor < t <= anchor+128 for t in ep.motion_frames) >= 4
    assert strategy().sampling_anchor_count(replace(ep, motion_frames=[])) == 0
    assert filt.slice_data(episode(action_supervised=False))[0].motion_frames is None


def test_missing_motion_data_fails_closed(monkeypatch):
    filt = StaticWindowFilter(keep_tail_ratio=0)
    monkeypatch.setattr(filt, '_compute', lambda *args: (None, None))
    with pytest.raises(ValueError, match='motion data'):
        filt.slice_data(episode())


def test_window_caption_task_fallback_and_cfg(tmp_path):
    path = tmp_path / 'caption.json'
    path.write_text(json.dumps({'ep': {'instruction':'finish the task', 'action_caption': {'0 60':'pick', '60 160':'place'}}}))
    ep = episode(caption_path=str(path))
    p = VGMixedCaptionTextProcessor(enable_cfg=True, cfg_fixed_ratio=1)
    assert p.process(ep, frame_idx=0, is_train=False)['prefix_text'] == 'The events in the current video window are: pick; place'
    assert p.process(ep, frame_idx=100, is_train=False)['prefix_text'] == 'The whole task instruction is: finish the task'
    assert p.process(ep, frame_idx=0, is_train=True, rng=random.Random(0))['prefix_text'] == ''
    assert caption_admits('/x/ep', dict(caption_only=True, caption_path=str(path)))
    assert not caption_admits('/x/other', dict(caption_only=True, caption_path=str(path)))


def test_gap_falls_back_not_partial_caption(tmp_path):
    path = tmp_path / 'caption.json'
    path.write_text(json.dumps({'ep': {'instruction':'task', 'action_caption': {'0 60':'pick', '65 200':'place'}}}))
    p = VGMixedCaptionTextProcessor(enable_cfg=False)
    assert p.process(episode(caption_path=str(path)), is_train=False)['prefix_text'].endswith(': task')
    with pytest.raises(ValueError, match='no usable'):
        p.process(episode(), is_train=False)


def test_episode_local_instruction(tmp_path):
    ep = tmp_path / 'ep'
    ep.mkdir()
    (ep/'instruction.json').write_text(json.dumps({'instruction':'fold cloth'}))
    out = VGMixedCaptionTextProcessor(enable_cfg=False).process(episode(path=str(ep)), is_train=False)
    assert out['prefix_text'] == 'The whole task instruction is: fold cloth'


def test_augmented_fallback_and_deterministic_eval(tmp_path):
    ep=tmp_path/'ep';ep.mkdir()
    (ep/'instruction.json').write_text(json.dumps({'ep':{
        'instruction_augmented':'pick then place',
        'detailed_instruction':'calibrate camera'}}))
    p=VGMixedCaptionTextProcessor(enable_cfg=False,
        instruction_key_prob={'instruction':0.5,'instruction_augmented':0.5})
    for train in (False,True):
        out=p.process(episode(path=str(ep)),is_train=train,rng=random.Random(1))
        assert out['prefix_text'].endswith(': pick then place')


def test_visual_motion_gate_static_noise_and_local_motion():
    still = np.zeros((72, 96, 3), dtype=np.uint8)
    assert motion_pairs([still]*65) == 0
    rng = np.random.default_rng(7)
    frames = [rng.integers(0, 3, size=still.shape, dtype=np.uint8) for _ in range(65)]
    assert motion_pairs(frames) == 0
    frames = []
    for i in range(65):
        image = still.copy()
        image[30:42, 20+i//2:28+i//2] = 255
        frames.append(image)
    # Add stationary background so registration doesn't follow the only object.
    for image in frames:
        image[15:22, 50:68] = 127
    assert motion_pairs(frames) >= 2


def test_video_only_discovery_needs_no_json(tmp_path):
    import av
    path = tmp_path/'ep'
    path.mkdir()
    with av.open(str(path/'faceImg.mp4'), mode='w') as c:
        stream = c.add_stream('mpeg4', rate=30)
        stream.width, stream.height, stream.pix_fmt = 96, 72, 'yuv420p'
        for _ in range(140):
            frame = av.VideoFrame.from_ndarray(np.zeros((72,96,3),dtype=np.uint8), format='rgb24')
            for packet in stream.encode(frame): c.mux(packet)
        for packet in stream.encode(): c.mux(packet)
    raw = discover_video(str(path), {'faceImg':'face_view', 'leftImg':'left_wrist_view'}, 128)
    assert raw['length'] == 140 and raw['cam_mapping'] == {'faceImg':'face_view'}

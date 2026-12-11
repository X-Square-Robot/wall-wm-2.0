import random
import pytest
from x2robot_dataset_v2.common.episode import Episode
from x2robot_dataset_v2.common.window_captions import window_captions, window_endpoint
from x2robot_dataset_v2.strategies.fixed_caption_window import FixedCaptionWindowStrategy
from x2robot_dataset_v2.processors.text.vg_fixed_caption_text_processor import VGFixedCaptionTextProcessor

PATHS = {'hq': ['/missing'], 'lq': ['/missing']}

def setup(frames=None, cuts=None):
    ep = Episode(path='/episode', num_frames=600, st_frame=0, ed_frame=600,
                 length=600, episode_type='domain_x', no_static_frames=frames,
                 scene_change_frames=cuts)
    s = FixedCaptionWindowStrategy(action_horizon=128, right_padding=False,
        params=dict(chunk_size=32, max_chunks=4, future_length=64, future_interval=2,
                    history_length=64, history_interval=2, history_units='raw',
                    caption_instruction_path=PATHS))
    timeline = [(0, 150, 'pick'), (150, 300, 'move'), (300, 450, 'place'), (450, 600, 'release')]
    s._timelines[(ep.path, ep.hq_caption)] = timeline
    return ep, s, timeline


def test_full_horizon_uses_filtered_frames_and_all_events():
    ep, s, timeline = setup(list(range(0, 600, 3)))
    p = VGFixedCaptionTextProcessor(instruction_path=PATHS, caption_horizon=128)
    p._timelines[(ep.path, ep.hq_caption)] = timeline
    for seed in range(30):
        a = s.prepare_sample({'_episode': ep, '_rng': random.Random(seed)})['_frame_local_idx']
        assert a + 128 < len(ep.no_static_frames)
        frame = ep.no_static_frames[a]
        end = window_endpoint(ep, frame, 128)
        assert end == ep.no_static_frames[a+128]
        expected = '; '.join(window_captions(timeline, frame, end))
        assert p({'_episode': ep, 'frame_idx': frame, '_is_train': False})['prefix_text'] == expected
        assert len(expected.split('; ')) >= 3
    assert s.required_margins == (0,128) and s.min_episode_frames == 129


def test_never_cross_scene_cuts_or_caption_gaps():
    ep, s, _ = setup(cuts=[200, 470])
    timeline = [(0, 180, 'pick'), (220, 600, 'place')]
    s._timelines[(ep.path, ep.hq_caption)] = timeline
    for seed in range(100):
        a = s.prepare_sample({'_episode': ep, '_rng': random.Random(seed)})['_frame_local_idx']
        assert not any(a < c <= a+128 for c in ep.scene_change_frames)
        assert window_captions(timeline, a, a+128)
    s._timelines[(ep.path, ep.hq_caption)] = [(0, 128, 'too short')]
    with pytest.raises(ValueError, match='no complete'):
        s.prepare_sample({'_episode': ep})


def test_caption_boundary_and_deduplication():
    timeline = [(0,10,'pick'), (10,20,'pick'), (20,30,'place'), (30,40,'pick')]
    assert window_captions(timeline,0,30) == ['pick','place','pick']
    assert window_captions(timeline,0,19) == ['pick']
    with pytest.raises(ValueError, match='gap'):
        window_captions([(0,10,'a'),(11,30,'b')],0,20)
    ep, _, _ = setup()
    with pytest.raises(ValueError, match='full real'):
        window_endpoint(ep,500,128)


def test_missing_timeline_is_not_negatively_cached(monkeypatch):
    import x2robot_dataset_v2.strategies.fixed_caption_window as module
    ep, s, timeline = setup()
    s._timelines.clear()
    monkeypatch.setattr(module, 'load_timeline', lambda *a: [])
    with pytest.raises(ValueError, match='available yet'):
        s.prepare_sample({'_episode': ep})
    assert not s._timelines
    monkeypatch.setattr(module, 'load_timeline', lambda *a: timeline)
    assert s.prepare_sample({'_episode': ep, '_rng': random.Random(3)})['_frame_local_idx'] + 128 < 600


def test_stratified_slots_are_distinct_legal_and_reproducible():
    from dataclasses import replace
    from x2robot_dataset_v2.samplers.frame_index import _apply_window_anchor_margins, X2RobotFrameIndex
    ep, strategy, _ = setup(cuts=[200, 470])
    strategy.anchors_per_episode = 8
    strategy._timelines[(ep.path, ep.hq_caption)] = [(0,180,'pick'), (220,600,'place')]
    ranges = strategy._anchor_ranges(ep)
    legal = [i for a,b in ranges for i in range(a,b+1)]
    trimmed = _apply_window_anchor_margins([ep], None, strategy=strategy)
    assert len(trimmed)==1 and trimmed[0].num_frames==8
    assert trimmed[0].no_static_frames == ep.no_static_frames
    idx = X2RobotFrameIndex(trimmed)
    runs=[]
    for generation in [0,0,1]:
        starts=[]
        for slot in range(len(idx)):
            view, local = idx.resolve(slot)
            from x2robot_dataset_v2.streaming.sampler_loop import stable_seed
            data = strategy.prepare_sample({'_episode':view,'_frame_local_idx':local,
                    '_rng':random.Random(stable_seed(17,slot,42,generation))})
            start=data['_frame_local_idx']; starts.append(start)
            assert start in legal[len(legal)*slot//8:len(legal)*(slot+1)//8]
            assert not any(start < c <= start+128 for c in ep.scene_change_frames)
        assert len(set(starts))==8
        runs.append(starts)
    assert runs[0]==runs[1] and runs[0]!=runs[2]
    assert strategy.sampling_anchor_count(replace(ep, num_frames=8, iter_st=0, iter_ed=8)) == 8


@pytest.mark.parametrize('length,count', [(128,0),(129,1),(132,4),(136,8),(600,8)])
def test_slots_cap_at_legal_start_count(length,count):
    from dataclasses import replace
    from x2robot_dataset_v2.samplers.frame_index import _apply_window_anchor_margins
    ep,s,_=setup();s.anchors_per_episode=8
    ep=replace(ep,ed_frame=length,length=length,num_frames=length)
    assert s.sampling_anchor_count(ep)==count
    trimmed=_apply_window_anchor_margins([ep],None,strategy=s)
    assert sum(e.num_frames for e in trimmed)==count
    if count:
        starts=[s.prepare_sample({'_episode':trimmed[0],'_frame_local_idx':i,'_rng':random.Random(i)})['_frame_local_idx'] for i in range(count)]
        assert len(set(starts))==count and max(starts)+128<length


def test_streaming_probe_slots_match_indexed_and_worker_mapping(monkeypatch):
    from x2robot_dataset_v2.streaming.probe import X2EpisodeProbe
    from x2robot_dataset_v2.streaming.sampler_loop import _episode_from_event
    from x2robot_dataset_v2.samplers.frame_index import _apply_window_anchor_margins
    ep,s,_=setup(list(range(0,600,3)));s.anchors_per_episode=8
    probe=X2EpisodeProbe(cam_mapping={}, episode_type='domain_a', data_config={}, window_cfg={'type':'fixed_window'})
    probe._strategy=s
    monkeypatch.setattr(probe,'_filtered_subs',lambda _: [ep])
    result=probe._probe_frame(ep)
    assert not result.rejected and result.anchor_ranges.tolist()==[[0,8]]
    view=_episode_from_event(result.meta['events'][0])
    indexed=_apply_window_anchor_margins([ep],None,strategy=s)[0]
    for slot in range(8):
        def sample(e):
            return s.prepare_sample({'_episode':e,'_frame_local_idx':slot,'_rng':random.Random(slot)})['_frame_local_idx']
        assert sample(view)==sample(indexed)
    s._timelines[(ep.path,ep.hq_caption)]=[(0,20,'too short')]
    assert probe._probe_frame(ep).rejected


def test_indexed_sampler_visits_all_virtual_slots():
    from x2robot_dataset_v2.samplers.frame_index import X2RobotFrameIndex, _apply_window_anchor_margins
    from x2robot_dataset_v2.samplers.data_source import DataSource
    from x2robot_dataset_v2.samplers.mot_episode_anchor_sampler import MotEpisodeAnchorSampler
    ep,s,_=setup();s.anchors_per_episode=8
    index=X2RobotFrameIndex(_apply_window_anchor_margins([ep],None,strategy=s))
    sampler=MotEpisodeAnchorSampler(sources=[DataSource('test',index)],batch_size=1,
        num_replicas=1,rank=0,anchor_stride=1,max_anchors_per_episode=8,seed=42)
    assert sorted(iter(sampler))==list(range(8))

import json
import random
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from x2robot_dataset_v2.common.episode import Episode
from x2robot_dataset_v2.strategies.mixed_caption_window import MixedCaptionWindowStrategy
from x2robot_dataset_v2.processors.text.vg_mixed_caption_text_processor import VGMixedCaptionTextProcessor
from x2robot_dataset_v2.processors.action.mixed_ee20_action_processor import MixedEE20ActionProcessor


def episode(**kwargs):
    return replace(Episode(path='/missing/ep', num_frames=400, st_frame=0,
                           ed_frame=400, length=400, episode_type='domain_x'), **kwargs)


def strategy(prob=1):
    return MixedCaptionWindowStrategy(action_horizon=128, right_padding=False,
        params=dict(chunk_size=32,max_chunks=4,future_length=64,future_interval=2,
                    history_length=64,history_interval=2,history_units='raw',
                    anchors_per_episode=8,video_only_single_event_probability=prob))


def make_episode(tmp_path):
    path=tmp_path/'captions.json'
    path.write_text(json.dumps({'ep':{'instruction':'whole task',
        'action_caption':{'0 80':'pick','80 180':'place','180 400':'wipe'}}}))
    return episode(action_supervised=False,caption_path=str(path))


def test_single_event_history_caption_mask_and_augmentation(tmp_path):
    ep=make_episode(tmp_path); s=strategy()
    p=VGMixedCaptionTextProcessor(enable_cfg=False)
    seen=[]
    class Aug:
        def apply(self,active,*args):
            seen.append(active)
            return [(a,b,'augmented '+text) for a,b,text in active]
    p.event_augmentation=Aug()
    dummy=SimpleNamespace(action_horizon=128,_chunk_size=32,low_dim_obs_horizon=1,
                          target_key='mot_action',action_horizon_ar=0,history_chunks=0)
    padded=0
    for seed in range(60):
        data=s.prepare_sample(dict(_episode=ep,_rng=random.Random(seed)))
        clipped=data['_episode']; anchor=clipped.st_frame+data['_frame_local_idx']
        assert clipped.single_event_window and ep.ed_frame==400
        a,b=clipped.event_bounds
        assert a<=anchor<clipped.ed_frame<=b
        steps=clipped.ed_frame-anchor-1
        assert 32<=steps<=128 and steps%8==0
        indices=s.compute(clipped,anchor)
        assert max(indices['future_indices'])<b
        assert clipped.st_frame==ep.st_frame  # history not reset at event start
        text=p.process(clipped,frame_idx=anchor,rng=random.Random(seed))['prefix_text']
        assert 'augmented ' in text and ';' not in text and 'whole task' not in text
        assert len(seen[-1])==1 and list(seen[-1][0][:2])==[a,b]
        out=MixedEE20ActionProcessor.process(dummy,clipped,frame_idx=anchor)
        assert not out['mot_action_dof_mask'].any()
        assert out['observation_valid_mask'].sum()==steps
        assert not out['observation_valid_mask'][steps:].any()
        padded+=steps<128
    assert padded>0


def test_action_eval_and_disabled_paths_unchanged(tmp_path):
    ep=make_episode(tmp_path)
    for supervised,train,prob in [(True,True,1),(False,False,1),(False,True,0)]:
        original=replace(ep,action_supervised=supervised)
        data=dict(_episode=original,_is_train=train,_rng=random.Random(11))
        result=strategy(prob).prepare_sample(data)
        reference=strategy(0).prepare_sample(dict(_episode=original,_is_train=train,_rng=random.Random(11)))
        assert result['_episode'] is original
        assert result['_frame_local_idx']==reference['_frame_local_idx']


def test_probability_and_reproducibility(tmp_path):
    ep=make_episode(tmp_path);s=strategy(.3); selected=0
    for seed in range(1000):
        a=s.prepare_sample(dict(_episode=ep,_rng=random.Random(seed)))
        b=s.prepare_sample(dict(_episode=ep,_rng=random.Random(seed)))
        assert a['_episode']==b['_episode'] and a['_frame_local_idx']==b['_frame_local_idx']
        selected+=a['_episode'].single_event_window
    assert 250<selected<350


def test_missing_ambiguous_short_caption_falls_back_before_selection(tmp_path):
    ep=make_episode(tmp_path)
    for events in ({},{'0 100':'a','50 200':'b'},{'0 20':'short'}):
        from pathlib import Path
        # Different paths avoid instruction loader cache reuse.
        path=tmp_path/f'caption{len(events)}_{len(str(events))}.json'
        path.write_text(json.dumps({'ep':{'action_caption':events}}))
        result=strategy().prepare_sample(dict(_episode=replace(ep,caption_path=str(path)),_rng=random.Random(0)))
        assert not result['_episode'].single_event_window


@pytest.mark.parametrize('p',[-.1,1.1,float('nan')])
def test_invalid_probability(p):
    with pytest.raises(ValueError):strategy(p)

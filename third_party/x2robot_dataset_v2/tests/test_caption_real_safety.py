import json
import random
from dataclasses import replace

import numpy as np
import pytest
import torch

from x2robot_dataset_v2.common.episode import Episode
from x2robot_dataset_v2.filters.takeover_filter import TakeoverFilter
from x2robot_dataset_v2.processors.action.action_jump import check_action_jumps, resolve_action_jump
from x2robot_dataset_v2.processors.action.chunk_relative_action import EE20_LAYOUT
from x2robot_dataset_v2.strategies.mixed_caption_window import MixedCaptionWindowStrategy

LIMITS = dict(max_position_step_m=.1, max_rotation_step_deg=45.)


def poses(n=129):
    a = np.zeros((n, 20))
    a[:, [3, 7, 13, 17]] = 1
    return a


@pytest.mark.parametrize('step', [1, 32, 64, 128])
def test_position_jumps_include_first_and_chunk_boundaries(step):
    a = poses()
    a[step:, 0] = .101
    with pytest.raises(ValueError, match='action jump'):
        check_action_jumps(a, np.ones_like(a, bool), EE20_LAYOUT, LIMITS, label='target')


def test_rotation_geodesic_not_component_range():
    a = poses()
    a[33:, 3:9] = [0, -1, 0, 1, 0, 0]  # valid 90deg rotation, every component <= 1
    with pytest.raises(ValueError, match='deg > 45deg'):
        check_action_jumps(a, np.ones_like(a, bool), EE20_LAYOUT, LIMITS, label='target')


def test_smooth_motion_gripper_switch_and_missing_dof():
    a = poses()
    a[:, 0] = np.arange(len(a)) * .003
    a[32:, 9] = 7.0
    a[60:, 10:13] = np.nan
    check_action_jumps(a, np.isfinite(a), EE20_LAYOUT, LIMITS, label='target')
    a[120:, 0] = 100
    valid = np.isfinite(a)
    valid[120:] = False
    check_action_jumps(a, valid, EE20_LAYOUT, LIMITS, label='padding')


@pytest.mark.parametrize('value', [0, -1, float('nan'), float('inf')])
def test_bad_thresholds(value):
    with pytest.raises(ValueError):
        resolve_action_jump(dict(LIMITS, max_position_step_m=value))


def test_takeover_fail_closed_and_history_with_lag(tmp_path):
    path = tmp_path/'task@TAKE_OVER_MODE@date'
    path.mkdir()
    ep = Episode(path=str(path), st_frame=0, ed_frame=700, num_frames=700,
                 length=700, episode_type='domain_x', av_sync_lag=3)
    filt = TakeoverFilter(mode='only_if_present', reject_unannotated_takeover=True,
                          min_segment_frames=129, read_episode_json_file_list=False)
    assert filt.slice(ep) == []
    ordinary = replace(ep, path=str(tmp_path/'task@MASTER_SLAVE_MODE@date'))
    assert filt.slice(ordinary) == [ordinary]
    (path/'diversity.json').write_text(json.dumps({'take_over': {
        '203 603': {'mode_type': '接管'}, '20 80': {'mode_type': '接管'}},
        'take_over_trim': {'203 603': {'start_trim_count': 10}}}))
    sub, = filt.slice(ep)
    assert (sub.st_frame, sub.ed_frame, sub.context_st_frame) == (210, 600, 0)
    strategy = MixedCaptionWindowStrategy(action_horizon=128, right_padding=False,
        params=dict(chunk_size=32, max_chunks=4, history_length=64, history_interval=2,
                    future_length=64, future_interval=2,
                    history_units='raw', anchors_per_episode=8, takeover_command_margin=8))
    for slot in range(8):
        data = strategy.prepare_sample(dict(_episode=sub, _rng=random.Random(slot), _frame_local_idx=slot))
        anchor = sub.st_frame + data['_frame_local_idx']
        for lag in range(-8, 9):
            assert sub.st_frame <= anchor+1+lag
            assert anchor+128+lag < sub.ed_frame
    hist, mask = strategy._history_slots(sub, 218)
    assert any(v and t < sub.st_frame for t, v in zip(hist, mask))
    # Too short for a full horizon plus the command alignment margin.
    assert strategy.sampling_anchor_count(replace(sub, ed_frame=340, num_frames=130)) == 0


def test_strict_takeover_changes_cache_identity():
    assert TakeoverFilter.cache_key_params({'reject_unannotated_takeover': True}) != TakeoverFilter.cache_key_params({'reject_unannotated_takeover': False})


def test_jump_guard_is_wired_before_target_normalization(tmp_path):
    from x2robot_dataset_v2.processors.action.chunk_relative_ee20_action_processor import ChunkRelativeEE20ActionProcessor
    p = ChunkRelativeEE20ActionProcessor(
        predict_action_keys=dict(zip(EE20_LAYOUT.predict_keys, EE20_LAYOUT.predict_key_dims)),
        obs_action_keys=dict(zip(EE20_LAYOUT.obs_keys, EE20_LAYOUT.predict_key_dims)),
        rotation_keys=[s.key for s in EE20_LAYOUT.rotation_slots], rotation_repr='rotation_6d',
        action_horizon=128, chunk_relative_targets=dict(chunk_size=32,
            action_stats_path=str(tmp_path/'not_needed.json'),
            proprio_stats_path=str(tmp_path/'not_needed.json'), action_jump=LIMITS))
    a, obs = poses(128), poses(1)
    a[64:, 0] = .2
    with pytest.raises(ValueError, match='action jump: target'):
        p._assemble_action_output(
            predict_slices=[a[:, s.slice] for s in EE20_LAYOUT.slots],
            predict_present_mask=[True]*6,
            obs_slices=[obs[:, s.slice] for s in EE20_LAYOUT.slots], obs_present_mask=[True]*6,
            episode=Episode(path='/test', episode_type='domain_x', num_frames=129,
                            st_frame=0, ed_frame=129, length=129),
            action_valid_mask=torch.ones(128, dtype=torch.bool), is_train=False, rng=None)

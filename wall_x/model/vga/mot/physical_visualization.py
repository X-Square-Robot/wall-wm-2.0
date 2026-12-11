"""Decode using the current dataset contract, never infer it from a run name."""
import numpy as np
from x2robot_dataset_v2.processors.action.chunk_relative_action import (
    load_chunk_relative_action_stats, apply_identity_centered_rotation_convention,
    expand_translation, unscale_translation_steps,
)
from x2robot_dataset_v2.processors.action.master_follower import master_follower_contract

def decode_physical(action, params, dataset_type, end_effector_type=None):
    t=params['chunk_relative_targets']
    mean,std=load_chunk_relative_action_stats(t['action_stats_path'],chunk_size=t['chunk_size'],
        dataset_type=dataset_type,end_effector_type=end_effector_type,
        rotation_normalization=t['rotation_normalization'],frame=t.get('frame','world'),
        normalization=t.get('normalization','zscore'),
        master_follower=master_follower_contract(params.get('master_follower')),
        translation_companding=t.get('translation_companding'),translation_step_scale=t.get('translation_step_scale'))
    if t['rotation_normalization']=='identity_centered_scalar':
        mean,std=apply_identity_centered_rotation_convention(mean,std)
    physical=np.asarray(action,dtype=np.float64)*std+mean
    comp=t.get('translation_companding') or {'type':'none'}
    if comp['type']=='radial_asinh':physical=expand_translation(physical,None,comp['knee_m'])
    physical=unscale_translation_steps(physical,None,t['chunk_size'],t.get('translation_step_scale'))
    for start in (0,10):physical[...,start:start+3]*=1000
    if not np.isfinite(physical).all():raise ValueError('Nonfinite decoded action; no silent clipping')
    return physical

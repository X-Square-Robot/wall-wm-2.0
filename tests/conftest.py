from pathlib import Path
import json

import pytest
import yaml

from tools.prepare_training import substitute


@pytest.fixture
def prepared_data_template(tmp_path):
    root = Path(__file__).resolve().parents[1]
    resources = tmp_path / 'training-resources'
    template = substitute(yaml.safe_load((root / 'configs/models/vga/data.yaml').read_text()), {
        'RESOURCE_ROOT': str(resources / 'caption_real_v2'),
        'LINEAR_RESOURCE_ROOT': str(resources / 'caption_real_linear200'),
        'SAVE_PATH': str(tmp_path / 'run'),
        'SOURCE_FILES': [],
        'AV_SYNC_SOURCE_ANCHORS': ['/configured/primary'],
        'MASTER_FOLLOWER_EPISODE_TYPES': ['domain_x', 'domain_e'],
        'PROPRIO_DROP_DOMAINS': [],
    })
    from x2robot_dataset_v2.processors.action.master_follower import (
        master_follower_contract,
    )
    action_params = template['dataset']['processors']['action']['params']
    targets = action_params['chunk_relative_targets']
    stats = {
        '_provenance': {
            'chunk_size': targets['chunk_size'],
            'frame': targets['frame'],
            'rotation_normalization': targets['rotation_normalization'],
            'normalization': targets['normalization'],
            'master_follower': master_follower_contract(action_params.get('master_follower')),
            'target_stream': 'master',
        },
        'domain_e': {key: {'mean': [0.0] * dim, 'std': [0.2] * dim}
                      for key, dim in action_params['predict_action_keys'].items()},
        'domain_x': {key: {'mean': [0.0] * dim, 'std': [0.2] * dim}
                      for key, dim in action_params['predict_action_keys'].items()},
    }
    for stat_path in ('action_stats_path', 'stats_fallback_path'):
        for dataset_type in ('domain_e', 'domain_x'):
            for key_name in ('follow_left_gripper', 'follow_right_gripper'):
                stats[dataset_type][key_name]['mean'] = [0.5]
        path = Path(targets[stat_path])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(stats))
    proprio = {
        '_provenance': dict(stats['_provenance']),
        **{
            dataset_type: {
                '_proprio': {
                    key: {'mean': [0.0] * dim, 'std': [1.0] * dim}
                    for key, dim in action_params['obs_action_keys'].items()
                }
            }
            for dataset_type in ('domain_e', 'domain_x')
        },
    }
    path = Path(targets['proprio_stats_path'])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(proprio))
    return template

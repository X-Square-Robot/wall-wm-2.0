import copy
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
from pathlib import Path
import shutil
import time

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('prepare_caption_real', ROOT / 'tools/prepare_training.py')
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


@pytest.fixture
def prepared_inputs(tmp_path):
    datalist = tmp_path / 'resource-bundle'
    root = datalist / 'pretrained/resources/caption_real_v1'
    root.mkdir(parents=True)
    linear = datalist / 'pretrained/resources/caption_real_linear200'
    linear.mkdir()
    for name in ('action_master.json', 'action_follower.json', 'event_augmentation.json'):
        (linear / name).write_text('{}')
    inventory = datalist / 'pretrained/real_robot/unit_a/2026-01.yml'
    inventory.parent.mkdir(parents=True)
    inventory.write_text('paths: []\n')
    content = {'sources': [{'name': 'caption_real', 'paths': [
        {'path': '${DATA_ROOT}/primary/robot/1/topic', 'action_supervised': True,
         'cam_mapping': {'faceImg': 'face_view'}, 'caption_path': ['${DATA_ROOT}/caption/instruction.json']},
        {'path': '${DATA_ROOT}/secondary/umi/topic', 'action_supervised': False},
    ]}]}
    files = {'sources/000.json': json.dumps(content), 'av_sync.json': '{}', 'exclude.json.gz': 'fixture',
             'stats/static_motion.json': '{}', 'stats/action_master.json': '{}', 'stats/action_follower.json': '{}'}
    for name, value in files.items():
        p = root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(value)
    manifest = dict(schema_version=1, default_data_root='/fixture/data', sources=['sources/000.json'],
                    files_sha256={n: mod.sha(root / n) for n in files},
                    inventory_files_sha256={str(inventory.relative_to(datalist)): mod.sha(inventory)},
                    counts={'output_topics': 2})
    (root / 'manifest.json').write_text(json.dumps(manifest))
    weights = tmp_path / '50k.safetensors'
    weights.write_bytes(b'fixture; not used for model loading')
    args = mod.parser().parse_args(['--resource-bundle', 'caption_real_v1', '--data-root', '/fixture/data', '--datalist', str(datalist), '--cache-root', str(tmp_path / 'cache'),
                                  '--save-path', str(tmp_path / 'run'), '--init-checkpoint', str(weights),
                                  '--node-rank', '0', '--timeout', '3',
                                  '--av-sync-source-anchors',
                                  '["/configured/primary", "/configured/secondary"]',
                                  '--master-follower-episode-types', '["dual_stream_domain"]',
                                  '--proprio-drop-domains', '[]'])
    return args, root


def test_empty_cache_no_git_no_audits_then_reuse(prepared_inputs):
    args, _ = prepared_inputs
    p = mod.prepare(args)
    train = yaml.safe_load((p / 'train.yml').read_text())
    data = yaml.safe_load((p / 'data.yml').read_text())['dataset']
    assert train['model']['mot_action_rope'] == 'content_memory'
    assert not train['checkpoint']['require_training_state']
    assert not train['checkpoint']['restore_dataset_state']
    assert data['window']['type'] == 'mixed_caption_window'
    target = data['processors']['action']['params']['chunk_relative_targets']
    assert target['translation_step_scale'] == {'type': 'none'}
    assert target['translation_companding'] == {'type': 'none'}
    assert 'caption_real_linear200' in target['action_stats_path']
    assert train['model']['mot_action_loss_noise_candidates'] == 1
    assert train['model']['mot_action_continuity']['contract'] == 'ee20_linear200'
    assert data['av_sync']['source_anchor'] == [
        '/configured/primary', '/configured/secondary',
    ]
    assert data['sources_include'] == data['streaming']['sources_include']
    assert json.loads(Path(data['sources_include'][0]).read_text())['sources'][0]['paths'][0]['path'].startswith('/fixture/data/')
    before = (p / 'ready.json').stat().st_mtime_ns
    assert mod.prepare(args) == p
    assert (p / 'ready.json').stat().st_mtime_ns == before
    assert not Path(args.save_path).exists()


def test_v2_admission_is_checked_and_injected(prepared_inputs):
    import gzip
    args, root = prepared_inputs
    db = b'fixture database bytes; validated by loader separately'
    import hashlib
    (root/'admission').mkdir()
    with gzip.open(root/'admission/admission.sqlite.gz','wb') as f:
        f.write(db)
    manifest=json.loads((root/'manifest.json').read_text())
    manifest['admission']={'path':'admission/admission.sqlite.gz',
                            'sha256':hashlib.sha256(db).hexdigest()}
    manifest['files_sha256']['admission/admission.sqlite.gz']=mod.sha(root/'admission/admission.sqlite.gz')
    (root/'manifest.json').write_text(json.dumps(manifest))
    prepared=mod.prepare(args)
    cfg=yaml.safe_load((prepared/'data.yml').read_text())['dataset']
    assert not (prepared/'admission.sqlite').exists()
    reject=next(f['params'] for f in cfg['filters'] if f['type']=='reject')
    assert 'admission_snapshot' not in reject
    assert reject['online_real_robot_qc'] is True
    assert cfg['processors']['action']['params']['master_follower']['vr_follower_pose']
    assert cfg['processors']['text']['params']['instruction_key_prob']=={'instruction':.5,'instruction_augmented':.5}


def test_root_relocation_and_content_hash_invalidation(prepared_inputs, tmp_path):
    args, root = prepared_inputs
    first = mod.prepare(args)
    args.data_root = '/another/data mirror'
    relocated = mod.prepare(args)
    assert relocated != first
    text = (relocated / 'sources/000.json').read_text()
    assert '/another/data mirror/' in text and '/fixture/data/' not in text
    args.av_sync_source_anchors = ['/another/source-anchor']
    relocated_anchors = mod.prepare(args)
    assert relocated_anchors != relocated
    assert yaml.safe_load((relocated_anchors / 'data.yml').read_text())[
        'dataset'
    ]['av_sync']['source_anchor'] == ['/another/source-anchor']
    (root / 'stats/action_master.json').write_text('{"changed": true}')
    with pytest.raises(ValueError, match='checksum mismatch'):
        mod.prepare(args)
    path = root / 'manifest.json'
    manifest = json.loads(path.read_text())
    manifest['files_sha256']['stats/action_master.json'] = mod.sha(root / 'stats/action_master.json')
    path.write_text(json.dumps(manifest))
    assert mod.prepare(args) != relocated


def test_inventory_changes_refused(prepared_inputs):
    args, root = prepared_inputs
    p = Path(args.datalist) / 'pretrained/real_robot/unit_a/new.yml'
    p.write_text('paths: []')
    with pytest.raises(ValueError, match='file set changed'):
        mod.prepare(args)
    p.unlink()
    p = p.with_name('2026-01.yml')
    p.write_text('paths: []\n# changed')
    with pytest.raises(ValueError, match='Inventory changed'):
        mod.prepare(args)


def test_rank_one_waits_for_atomic_rank_zero(prepared_inputs):
    args, _ = prepared_inputs
    worker = copy.copy(args)
    worker.node_rank = 1
    with ThreadPoolExecutor(max_workers=2) as pool:
        waiting = pool.submit(mod.prepare, worker)
        time.sleep(.1)
        assert not waiting.done()
        first = pool.submit(mod.prepare, args)
        assert first.result() == waiting.result()
    assert not list(Path(args.cache_root).glob('.*.*/train.yml'))


def test_worker_timeout_is_bounded(prepared_inputs):
    args, _ = prepared_inputs
    args.node_rank = 1
    args.timeout = .1
    with pytest.raises(TimeoutError, match='rank 0'):
        mod.prepare(args)


def test_corrupt_cache_is_not_overwritten(prepared_inputs):
    args, _ = prepared_inputs
    p = mod.prepare(args)
    (p / 'data.yml').write_text('corrupt')
    with pytest.raises(ValueError, match='cache modified'):
        mod.prepare(args)
    assert (p / 'data.yml').read_text() == 'corrupt'


def test_checkpoint_gate_and_provenance(prepared_inputs):
    args, _ = prepared_inputs
    args.capture_provenance = True
    mod.prepare(args)
    dest = Path(args.save_path) / 'recipe_provenance'
    import subprocess
    expected_commit = (
        subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
        if (Path(__file__).resolve().parents[1] / '.git').exists()
        else None
    )
    assert (
        json.loads((dest / 'code_versions.json').read_text())['repository_commit']
        == expected_commit
    )
    assert (dest / 'resources.json').is_file()
    marker = Path(args.save_path) / 'model.safetensors'
    marker.write_bytes(b'do not overwrite')
    with pytest.raises(ValueError, match='Output already nonempty'):
        mod.prepare(args)
    assert marker.read_bytes() == b'do not overwrite'


def test_nonempty_output_guard_no_side_effect(prepared_inputs):
    args, _ = prepared_inputs
    args.capture_provenance = True
    save = Path(args.save_path)
    save.mkdir()
    (save / 'user-file').write_text('keep')
    with pytest.raises(ValueError, match='nonempty'):
        mod.prepare(args)
    assert sorted(p.name for p in save.iterdir()) == ['user-file']


def test_config_only_has_no_checkpoint_or_output_requirement(prepared_inputs):
    args, _ = prepared_inputs
    Path(args.init_checkpoint).unlink()
    with pytest.raises(ValueError, match='initialization weights'):
        mod.prepare(args)
    args.config_only = True
    mod.prepare(args)
    assert not Path(args.save_path).exists()
    args.capture_provenance = True
    with pytest.raises(ValueError, match='must not create'):
        mod.prepare(args)


def test_resource_path_escape_rejected(prepared_inputs):
    _, root = prepared_inputs
    for name in ('../manifest.json', str(root / 'manifest.json')):
        with pytest.raises(ValueError, match='relative paths'):
            mod.safe_member(root, name)


def test_full_state_resume(prepared_inputs, tmp_path):
    args, _ = prepared_inputs
    args.init_checkpoint = None
    args.resume_checkpoint = str(tmp_path / 'checkpoint_5000')
    checkpoint = Path(args.resume_checkpoint)
    checkpoint.mkdir()
    with pytest.raises(ValueError, match='Incomplete training-state'):
        mod.prepare(args)
    for name in ('model.safetensors', 'optimizer.pt', 'scheduler.pt', 'global_step.pth',
                 'current_epoch.pth', 'world_size.pth', 'seed.pth', 'rng_state.pt', 'config.yml'):
        (checkpoint / name).write_bytes(b'fixture')
    prepared = mod.prepare(args)
    ckpt = yaml.safe_load((prepared / 'train.yml').read_text())['checkpoint']
    assert ckpt['resume_from'] == str(checkpoint)
    assert ckpt['require_training_state'] is True
    assert ckpt['restore_dataset_state'] is False
    assert ckpt['rebase_learning_rate'] is False
    args.init_checkpoint = 'weights.safetensors'
    with pytest.raises(ValueError, match='mutually exclusive'):
        mod.prepare(args)
    args.init_checkpoint = None
    args.save_path = str(checkpoint)
    with pytest.raises(ValueError, match='contain one another'):
        mod.prepare(args)
    args.save_path = None
    with pytest.raises(ValueError, match='explicit new SAVE_PATH'):
        mod.prepare(args)


def test_data_mount_is_required(prepared_inputs):
    args, _ = prepared_inputs
    args.data_root = None
    with pytest.raises(ValueError, match='DATA_ROOT'):
        mod.prepare(args)


def test_enabled_av_sync_requires_explicit_absolute_anchors(prepared_inputs):
    args, _ = prepared_inputs
    args.av_sync_source_anchors = []
    with pytest.raises(ValueError, match='AV_SYNC_SOURCE_ANCHORS'):
        mod.prepare(args)
    args.av_sync_source_anchors = ['relative/source-anchor']
    with pytest.raises(ValueError, match='absolute'):
        mod.prepare(args)


def test_master_follower_domains_must_be_named(prepared_inputs):
    args, _ = prepared_inputs
    args.master_follower_episode_types = []
    with pytest.raises(ValueError, match='MASTER_FOLLOWER_EPISODE_TYPES'):
        mod.prepare(args)
    args.master_follower_episode_types = 'dual_stream_domain'
    with pytest.raises(ValueError, match='JSON list'):
        mod.prepare(args)
    args.master_follower_episode_types = ['dual_stream_domain']
    args.proprio_drop_domains = None
    with pytest.raises(ValueError, match='PROPRIO_DROP_DOMAINS'):
        mod.prepare(args)
    args.proprio_drop_domains = ['proprio_free_domain']
    action = yaml.safe_load((mod.prepare(args) / 'data.yml').read_text())[
        'dataset']['processors']['action']['params']
    assert action['master_follower']['episode_types'] == ['dual_stream_domain']
    assert action['chunk_relative_targets']['proprio_drop_domains'] == ['proprio_free_domain']


def test_external_resource_root_is_required(prepared_inputs):
    args, _ = prepared_inputs
    args.datalist = None
    with pytest.raises(ValueError, match='DATALIST_ROOT'):
        mod.prepare(args)


def test_disabled_av_sync_does_not_require_anchors(prepared_inputs, tmp_path):
    args, _ = prepared_inputs
    template = yaml.safe_load(Path(args.data_template).read_text())
    template['dataset']['av_sync']['enabled'] = False
    args.data_template = str(tmp_path / 'disabled-av-sync.yml')
    Path(args.data_template).write_text(yaml.safe_dump(template))
    args.av_sync_source_anchors = []
    args.init_checkpoint = None
    prepared = mod.prepare(args)
    data = yaml.safe_load((prepared / 'data.yml').read_text())['dataset']
    assert data['av_sync']['enabled'] is False
    assert data['av_sync']['source_anchor'] == []


def test_default_wan_initialization_and_latest_recipe(prepared_inputs):
    args, _ = prepared_inputs
    args.init_checkpoint = None
    prepared = mod.prepare(args)
    train = yaml.safe_load((prepared / 'train.yml').read_text())
    data = yaml.safe_load((prepared / 'data.yml').read_text())['dataset']
    assert train['checkpoint']['resume_from'] is None
    assert not train['checkpoint']['require_training_state']
    assert not train['checkpoint']['restore_dataset_state']
    assert train['model']['model_id_with_origin_paths'] == [
        'Wan-AI/Wan2.2-TI2V-5B:diffusion_pytorch_model*.safetensors',
        'Wan-AI/Wan2.2-TI2V-5B:models_t5_umt5-xxl-enc-bf16.pth',
        'Wan-AI/Wan2.2-TI2V-5B:Wan2.2_VAE.pth',
    ]
    assert not any('clip' in name.lower() for name in train['model']['model_id_with_origin_paths'])
    assert train['model']['optimizations']['vae_full_sequence'] is False
    assert train['hyperparams']['gradient_accumulation_steps'] == 4
    assert train['hyperparams']['batch_size_per_gpu'] == 1
    assert train['model']['mot_batch_video_history'] is True
    assert data['window']['params']['video_only_single_event_probability'] == .3


def test_latest_source_overlay_is_used_and_relocated(prepared_inputs):
    args, root = prepared_inputs
    v2 = root.with_name('caption_real_v2')
    shutil.copytree(root, v2)
    overlay = root.with_name('caption_real_window_motion_jfs_v1')
    (overlay / 'sources').mkdir(parents=True)
    source = json.loads((root / 'sources/000.json').read_text())
    source['sources'][0]['paths'][0]['action_supervised'] = False
    (overlay / 'sources/000.json').write_text(
        json.dumps(source).replace('${DATA_ROOT}', '/original/jfs'))
    manifest = {
        'schema_version': 1, 'kind': 'source_list_overlay', 'data_root': '/original/jfs',
        'parent_sources_sha256': {'000.json': mod.sha(v2 / 'sources/000.json')},
        'sources': ['sources/000.json'],
        'files_sha256': {'sources/000.json': mod.sha(overlay / 'sources/000.json')},
    }
    (overlay / 'manifest.json').write_text(json.dumps(manifest))
    args.resource_bundle = 'caption_real_v2'
    args.data_root = '/relocated/jfs'
    args.init_checkpoint = None
    prepared = mod.prepare(args)
    row = json.loads((prepared / 'sources/000.json').read_text())['sources'][0]['paths'][0]
    assert row['action_supervised'] is False
    assert row['path'].startswith('/relocated/jfs/')
    (overlay / 'sources/000.json').write_text('{}')
    with pytest.raises(ValueError, match='Overlay checksum mismatch'):
        mod.prepare(args)

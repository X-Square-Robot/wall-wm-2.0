#!/usr/bin/env python3
"""Resolve the VGA training recipe against an externally supplied resource bundle.

Only paths are materialized. No audit reports, raw-data scan, Git history lookup,
statistics recomputation, or model initialization occurs during preparation.
Rank 0 publishes a content-addressed cache atomically; peers verify and reuse it.
"""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import gzip
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

import yaml

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / 'configs'
DEFAULT_CHECKPOINT_ROOT = str(REPO / 'runs')


def load_yaml_mapping(path):
    """Reject empty/truncated recipes before using their configuration fields."""
    path = Path(path)
    content = path.read_text()
    value = yaml.safe_load(content)
    if not isinstance(value, dict) or not value:
        raise ValueError(
            f'Invalid recipe YAML: {path} ({len(content.encode())} bytes); '
            'expected a nonempty mapping. Verify the source and transfer checksum '
            'before launching; do not fall back to a default recipe.'
        )
    return value


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def safe_member(root, name):
    if Path(name).is_absolute() or '..' in Path(name).parts:
        raise ValueError(f'Resource members must be relative paths: {name}')
    path = (root / name).resolve()
    path.relative_to(root.resolve())
    if not path.is_file():
        raise ValueError(f'Missing resource: {path}')
    return path


def validate_bundle(datalist, bundle='caption_real_v1'):
    if bundle not in ('caption_real_v1', 'caption_real_v2'):
        raise ValueError('Unknown resource bundle')
    root = datalist / 'pretrained/resources' / bundle
    manifest_path = root / 'manifest.json'
    if not manifest_path.is_file():
        raise ValueError(f'Missing {manifest_path}; provide the authorized resource bundle')
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('schema_version') != 1:
        raise ValueError('Unsupported resource schema')
    required = set(manifest['sources']) | {'av_sync.json', 'exclude.json.gz',
        'stats/static_motion.json', 'stats/action_master.json', 'stats/action_follower.json'}
    if not manifest['sources'] or not required <= manifest['files_sha256'].keys():
        raise ValueError('Resource manifest does not cover every required file')
    for name, expected in manifest['files_sha256'].items():
        if sha(safe_member(root, name)) != expected:
            raise ValueError(f'Resource checksum mismatch: {name}; publish a new consistent bundle')
    for name, expected in manifest['inventory_files_sha256'].items():
        if sha(safe_member(datalist, name)) != expected:
            raise ValueError(f'Inventory changed: {name}; rebuild the published resource snapshot first')
    actual = {str(p.relative_to(datalist)) for area in ('real_robot', 'caption')
              for p in (datalist / 'pretrained' / area).rglob('*.yml')}
    if actual != set(manifest['inventory_files_sha256']):
        raise ValueError('Inventory file set changed; rebuild the published resource snapshot first')
    return root, manifest, sha(manifest_path)


def substitute(value, variables):
    if isinstance(value, dict):
        return {k: substitute(v, variables) for k, v in value.items()}
    if isinstance(value, list):
        return [substitute(v, variables) for v in value]
    if not isinstance(value, str):
        return value
    match = re.fullmatch(r'\$\{([A-Z_]+)\}', value)
    if match and match[1] in variables:
        return variables[match[1]]
    def replace(match):
        if match[1] not in variables or not isinstance(variables[match[1]], str):
            raise ValueError(f'Unknown/non-scalar recipe variable: {match[0]}')
        return variables[match[1]]
    return re.sub(r'\$\{([A-Z_]+)\}', replace, value)


def git_revision(root):
    try:
        return subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'],
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None  # exported sources suffice; content hashes are authoritative


@contextmanager
def lock(path, timeout):
    with path.open('a') as stream:
        deadline = time.monotonic() + timeout
        while True:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f'Timed out waiting for recipe lock: {path}')
                time.sleep(.2)
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def verify_cache(folder, fingerprint):
    record = json.loads((folder / 'ready.json').read_text())
    if record['fingerprint'] != fingerprint:
        raise ValueError(f'Unexpected cache fingerprint: {folder}')
    for name, digest in record['generated_sha256'].items():
        if sha(safe_member(folder, name)) != digest:
            raise ValueError(f'Prepared cache modified: {folder / name}; choose a new cache root')
    return record


def prepare(args):
    if args.resume_checkpoint and args.init_checkpoint:
        raise ValueError('RESUME_CHECKPOINT and INIT_CHECKPOINT are mutually exclusive')
    if args.resume_checkpoint and not args.save_path:
        raise ValueError('Full-state resume requires an explicit new SAVE_PATH')
    if args.node_rank < 0 or args.timeout <= 0:
        raise ValueError('node_rank must be nonnegative and timeout must be positive')
    if args.config_only and args.capture_provenance:
        raise ValueError('config-only must not create a training output/provenance directory')
    if not args.datalist:
        raise ValueError(
            'DATALIST_ROOT must explicitly name the externally supplied training-resource bundle'
        )
    datalist = Path(args.datalist).resolve()
    resource, manifest, resource_digest = validate_bundle(datalist, getattr(args, 'resource_bundle', 'caption_real_v1'))
    linear_resource = datalist / 'pretrained/resources/caption_real_linear200'
    linear_hashes = {name: sha(safe_member(linear_resource, name)) for name in
                     ('action_master.json', 'action_follower.json', 'event_augmentation.json')}
    source_resource = resource
    source_names = manifest['sources']
    overlay_digest = None
    overlay_root = None
    if args.resource_bundle == 'caption_real_v2':
        source_resource = datalist / 'pretrained/resources' / getattr(args, 'source_overlay', 'caption_real_window_motion_jfs_v1')
        overlay = json.loads((source_resource / 'manifest.json').read_text())
        if overlay.get('kind') != 'source_list_overlay' or overlay.get('schema_version') != 1:
            raise ValueError('Invalid desktop-action source overlay')
        for name, expected in overlay['parent_sources_sha256'].items():
            if sha(safe_member(resource, 'sources/' + name)) != expected:
                raise ValueError(f'Overlay parent mismatch: {name}')
        source_names = overlay['sources']
        for name in source_names:
            if sha(safe_member(source_resource, name)) != overlay['files_sha256'][name]:
                raise ValueError(f'Overlay checksum mismatch: {name}')
        overlay_digest = sha(source_resource / 'manifest.json')
        overlay_root = overlay['data_root']
    if not args.data_root:
        raise ValueError('DATA_ROOT must explicitly name the deployment data mount')
    data_root = str(Path(args.data_root).resolve())
    checkpoint_root = str(Path(args.checkpoint_root).resolve())
    save_path = str(Path(args.save_path or Path(checkpoint_root) / 'wan22_ti2v5b').resolve())
    data_template = load_yaml_mapping(args.data_template)
    av_sync = data_template.get('dataset', {}).get('av_sync')
    av_sync_enabled = isinstance(av_sync, dict) and av_sync.get('enabled', True)
    anchors = args.av_sync_source_anchors
    if av_sync_enabled:
        if (not isinstance(anchors, list) or not anchors
                or not all(isinstance(anchor, str) and os.path.isabs(anchor)
                           for anchor in anchors)):
            raise ValueError(
                'AV_SYNC_SOURCE_ANCHORS must be a nonempty JSON list of absolute paths '
                'when AV-sync is enabled'
            )
        anchors = [os.path.normpath(anchor) for anchor in anchors]
    else:
        anchors = []
        if isinstance(av_sync, dict):
            av_sync['source_anchor'] = []
    action_params = (data_template.get('dataset', {}).get('processors', {})
                     .get('action', {}).get('params', {}))
    chunk_targets = action_params.get('chunk_relative_targets')
    proprio_drop_domains = args.proprio_drop_domains
    if proprio_drop_domains is None:
        if (isinstance(chunk_targets, dict)
                and chunk_targets.get('proprio_drop_domains') == '${PROPRIO_DROP_DOMAINS}'):
            raise ValueError(
                'PROPRIO_DROP_DOMAINS must be set to a JSON list naming the dataset '
                'types trained without proprioception; use [] when there are none'
            )
        proprio_drop_domains = []
    domain_lists = {'MASTER_FOLLOWER_EPISODE_TYPES': args.master_follower_episode_types,
                    'PROPRIO_DROP_DOMAINS': proprio_drop_domains}
    for name, value in domain_lists.items():
        if not isinstance(value, list) or not all(isinstance(v, str) and v for v in value):
            raise ValueError(f'{name} must be a JSON list of dataset-type names')
    master_follower = action_params.get('master_follower')
    if (isinstance(master_follower, dict)
            and master_follower.get('episode_types') == '${MASTER_FOLLOWER_EPISODE_TYPES}'
            and not domain_lists['MASTER_FOLLOWER_EPISODE_TYPES']):
        raise ValueError(
            'MASTER_FOLLOWER_EPISODE_TYPES must be a nonempty JSON list naming the '
            'dataset types that carry master/follower action streams'
        )
    resource_counts = overlay.get('counts', manifest['counts']) if overlay_root else manifest['counts']
    inputs = {
        'resource_manifest_sha256': resource_digest,
        'source_overlay_sha256': overlay_digest,
        'linear_resource_sha256': linear_hashes,
        'train_template_sha256': sha(Path(args.train_template)),
        'data_template_sha256': sha(Path(args.data_template)),
        'preparer_sha256': sha(Path(__file__)),
        'datalist_root': str(datalist), 'data_root': data_root,
        'checkpoint_root': checkpoint_root, 'save_path': save_path,
        'av_sync_source_anchors': anchors,
        'domain_lists': domain_lists,
        'init_checkpoint': str(Path(args.init_checkpoint).resolve()) if args.init_checkpoint else None,
        'resume_checkpoint': str(Path(args.resume_checkpoint).resolve()) if args.resume_checkpoint else None,
    }
    fingerprint = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    cache = Path(args.cache_root).resolve()
    final = cache / fingerprint
    variables = {'DATA_ROOT': data_root, 'RESOURCE_ROOT': str(resource), 'SAVE_PATH': save_path,
                 'LINEAR_RESOURCE_ROOT': str(linear_resource),
                 'CHECKPOINT_ROOT': checkpoint_root, 'PREPARED_DIR': str(final),
                 'AV_SYNC_SOURCE_ANCHORS': anchors, **domain_lists,
                 'SOURCE_FILES': [str(final / name) for name in source_names]}
    train = substitute(load_yaml_mapping(args.train_template), variables)
    data = substitute(data_template, variables)
    ds = data['dataset']
    if train['model'].get('mot_mosaic_layout') == 'top_384x480':
        vision = ds['processors']['vision']['params']
        expected_tiles = {'face_view': [320, 384], 'left_wrist_view': [160, 192], 'right_wrist_view': [160, 192]}
        if ((train['model']['height'], train['model']['width']) != (480, 384)
                or vision.get('resize_mode') != 'fixed'
                or vision.get('fixed_interpolation') != 'bicubic'
                or vision.get('fixed_size_by_camera') != expected_tiles
                or vision.get('fixed_letterbox', False)
                or vision.get('cam_augmentation_args')):
            raise ValueError('top_384x480 requires single bicubic resize to final camera tiles')
    if source_resource.name in ('caption_real_window_motion_jfs_v1', 'caption_only_window_motion_jfs_v1'):
        motion_gate = ds.get('processors', {}).get('action', {}).get('params', {}).get('platform_motion_filter', {})
        if not motion_gate.get('enabled', False):
            raise ValueError('Window-motion source overlay requires the online platform_motion_filter')
    admission = manifest.get('admission')
    if admission:
        rejects = [f for f in ds.get('filters', []) if f['type'] == 'reject']
        if len(rejects) != 1:
            raise ValueError('QC snapshot requires exactly one reject filter')
        rejects[0].setdefault('params', {})['online_real_robot_qc'] = True
        ds['processors']['action']['params']['master_follower']['vr_follower_pose'] = True
        ds['processors']['text']['params']['instruction_key_prob'] = {
            'instruction': .5, 'instruction_augmented': .5}
    strict_takeover = any(f['type'] == 'takeover' and
                          f.get('params', {}).get('reject_unannotated_takeover')
                          for f in ds.get('filters', []))
    if strict_takeover:
        lag = ds['processors']['action']['params'].get('master_follower', {}).get('lag', {})
        bound = max(abs(int(lag.get('fixed_lag', 0))), int(lag.get('max_lag', 0)))
        margin = int(ds['window']['params'].get('takeover_command_margin', 0))
        if margin < bound:
            raise ValueError('takeover_command_margin must cover master/follower lag bounds')
    if args.init_checkpoint:
        train['checkpoint']['resume_from'] = inputs['init_checkpoint']
    ckpt = train['checkpoint']
    if args.resume_checkpoint:
        ckpt.update(resume_from=inputs['resume_checkpoint'], require_training_state=True,
                    restore_dataset_state=False, rebase_learning_rate=False)
    init = Path(ckpt['resume_from']) if ckpt.get('resume_from') else None
    if args.resume_checkpoint:
        if init.suffix == '.safetensors':
            raise ValueError('RESUME_CHECKPOINT must be a complete checkpoint DIRECTORY')
        if not args.config_only:
            required = ('model.safetensors', 'optimizer.pt', 'scheduler.pt', 'global_step.pth',
                        'current_epoch.pth', 'world_size.pth', 'seed.pth', 'rng_state.pt', 'config.yml')
            missing = [name for name in required if not (init / name).is_file()
                       or (init / name).stat().st_size == 0]
            if missing:
                raise ValueError(f'Incomplete training-state checkpoint {init}: {missing}')
    elif init is not None:
        if init.suffix != '.safetensors' or ckpt.get('require_training_state') or ckpt.get('restore_dataset_state'):
            raise ValueError('Use RESUME_CHECKPOINT for a training-state directory resume')
        if not args.config_only and (not init.is_file() or init.stat().st_size == 0):
            raise ValueError(f'Missing/empty initialization weights: {init}; set INIT_CHECKPOINT to the weights file')
    elif ckpt.get('require_training_state') or ckpt.get('restore_dataset_state'):
        raise ValueError('Wan initialization must not require training or dataset state')
    if init is not None and (init == Path(save_path) or Path(save_path) in init.parents or init in Path(save_path).parents):
        raise ValueError('Checkpoint and new output directory must not contain one another')
    if args.node_rank == 0:
        cache.mkdir(parents=True, exist_ok=True)
        with lock(cache / (fingerprint + '.lock'), args.timeout):
            if not final.exists():
                staging = Path(tempfile.mkdtemp(prefix='.' + fingerprint + '.', dir=cache))
                generated = {}
                def write(name, value, is_json=False):
                    path = staging / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    content = (json.dumps(value, ensure_ascii=False, sort_keys=True) + '\n' if is_json
                               else yaml.safe_dump(value, sort_keys=False, allow_unicode=True))
                    path.write_text(content)
                    generated[name] = sha(path)
                try:
                    for name in source_names:
                        source_text = (source_resource / name).read_text()
                        if overlay_root:
                            source_text = source_text.replace(overlay_root, '${DATA_ROOT}')
                        write(name, substitute(json.loads(source_text), variables), True)
                    write('data.yml', data)
                    write('train.yml', train)
                    record = dict(fingerprint=fingerprint, inputs=inputs, counts=resource_counts,
                                  generated_sha256=generated)
                    (staging / 'ready.json').write_text(json.dumps(record, sort_keys=True, indent=2) + '\n')
                    os.rename(staging, final)
                except BaseException:
                    shutil.rmtree(staging)  # only this invocation's mkdtemp
                    raise
    else:
        deadline = time.monotonic() + args.timeout
        while not (final / 'ready.json').is_file():
            if time.monotonic() >= deadline:
                raise TimeoutError(f'Rank {args.node_rank} waiting for rank 0 recipe: {final}; '
                                   'verify shared cache paths and rank-0 logs')
            time.sleep(.2)
    record = verify_cache(final, fingerprint)
    if sha(resource / 'manifest.json') != resource_digest:
        raise ValueError('Datalist resource manifest changed during preparation; retry')
    if args.capture_provenance and args.node_rank == 0:
        record_run(Path(save_path), final, record, resource, datalist)
    print(f'Resources: {resource} ({resource_digest[:12]}); '
          f'topics={resource_counts.get("topics", resource_counts.get("output_topics"))}; init={init}; save={save_path}', file=sys.stderr)
    print(final / 'train.yml')
    return final


def record_run(save, prepared, record, resource, datalist):
    """Do not restart into training output; preserve reproducibility before launch."""
    allowed = {'recipe_provenance', '.recipe_start.lock'}
    if save.exists() and any(p.name not in allowed for p in save.iterdir()):
        raise ValueError(f'Output already nonempty: {save}; choose SAVE_PATH for a new experiment')
    save.mkdir(parents=True, exist_ok=True)
    with lock(save / '.recipe_start.lock', 30):
        if any(p.name not in allowed for p in save.iterdir()):
            raise ValueError(f'Output already nonempty: {save}; choose SAVE_PATH for a new experiment')
        dest = save / 'recipe_provenance'
        if dest.is_symlink():
            raise ValueError(f'Provenance directory must not be a symlink: {dest}')
        if dest.exists():
            existing = json.loads((dest / 'ready.json').read_text())
            if existing['fingerprint'] != record['fingerprint']:
                raise ValueError(f'Output belongs to a different experiment: {save}')
        else:
            dest.mkdir()
        for name in ('train.yml', 'data.yml', 'ready.json'):
            shutil.copyfile(prepared / name, dest / name)
        shutil.copyfile(resource / 'manifest.json', dest / 'resources.json')
        (dest / 'code_versions.json').write_text(json.dumps({
            'repository_commit': git_revision(REPO),
            'note': 'Recipe and resource content hashes identify the resolved training inputs.',
        }, indent=2) + '\n')


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--datalist', default=os.environ.get('DATALIST_ROOT'))
    p.add_argument('--resource-bundle', choices=('caption_real_v1','caption_real_v2'),
                   default=os.environ.get('CAPTION_REAL_RESOURCE_BUNDLE','caption_real_v2'))
    p.add_argument('--data-root', default=os.environ.get('DATA_ROOT'))
    p.add_argument('--av-sync-source-anchors', type=json.loads,
                   default=json.loads(os.environ.get('AV_SYNC_SOURCE_ANCHORS', '[]')),
                   help='JSON list of absolute source anchors for AV-sync topic matching')
    p.add_argument('--master-follower-episode-types', type=json.loads,
                   default=json.loads(os.environ.get('MASTER_FOLLOWER_EPISODE_TYPES', '[]')),
                   help='JSON list of dataset types that carry master/follower action streams')
    p.add_argument('--proprio-drop-domains', type=json.loads,
                   default=json.loads(os.environ.get('PROPRIO_DROP_DOMAINS', 'null')),
                   help='JSON list of dataset types trained without proprioception; [] for none')
    p.add_argument('--source-overlay', default=os.environ.get('SOURCE_OVERLAY', 'caption_real_window_motion_jfs_v1'))
    p.add_argument('--checkpoint-root', default=os.environ.get('CHECKPOINT_ROOT', DEFAULT_CHECKPOINT_ROOT))
    p.add_argument('--init-checkpoint', default=os.environ.get('INIT_CHECKPOINT'))
    p.add_argument('--resume-checkpoint', default=os.environ.get('RESUME_CHECKPOINT'),
                   help='Complete SFT checkpoint directory; keep training state, rebuild data state')
    p.add_argument('--save-path', default=os.environ.get('SAVE_PATH'))
    p.add_argument('--cache-root', default=os.environ.get('PREPARE_CACHE_ROOT', str(REPO / 'runs/prepared')))
    p.add_argument('--train-template', default=os.environ.get('TRAIN_TEMPLATE', str(CONFIG / 'models/vga/optimized_infra.yaml')))
    p.add_argument('--data-template', default=os.environ.get('DATA_TEMPLATE', str(CONFIG / 'models/vga/data_direct.yaml')))
    p.add_argument('--node-rank', type=int, default=int(os.environ.get('NODE_RANK', '0')))
    p.add_argument('--timeout', type=float, default=float(os.environ.get('PREPARE_TIMEOUT', '600')))
    p.add_argument('--config-only', action='store_true', help='CPU validation; do not require weight files')
    p.add_argument('--capture-provenance', action='store_true', help='Guard and record a fresh run before training')
    return p


if __name__ == '__main__':
    try:
        prepare(parser().parse_args())
    except (ValueError, OSError, KeyError, TimeoutError) as exc:
        raise SystemExit(f'Caption-real preparation failed: {exc}')

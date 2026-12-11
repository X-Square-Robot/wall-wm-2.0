import copy
from pathlib import Path
import sys
import types

import pytest
import yaml

from tools.check_vga_runtime import check_storage_backend
import tools.check_vga_runtime as runtime
from wall_x.data.backends.x2robot_v2.build import _resolve_v2_dataset_config
from tools.prepare_training import substitute


ROOT = Path(__file__).resolve().parents[1]


def test_direct_template_preserves_recipe_and_baseline_scheduler_controls(tmp_path):
    variables = {
        'DATA_ROOT': '/deployment/data',
        'SOURCE_FILES': ['prepared/sources/000.json'],
        'RESOURCE_ROOT': 'resources/caption_real',
        'LINEAR_RESOURCE_ROOT': 'resources/linear',
        'SAVE_PATH': '/deployment/run',
        'AV_SYNC_SOURCE_ANCHORS': ['/deployment/data/primary'],
        'MASTER_FOLLOWER_EPISODE_TYPES': ['dual_stream_domain'],
        'PROPRIO_DROP_DOMAINS': [],
    }
    original = yaml.safe_load((ROOT / 'configs/models/vga/data.yaml').read_text())
    direct_raw = yaml.safe_load((ROOT / 'configs/models/vga/data_direct.yaml').read_text())
    direct = copy.deepcopy(direct_raw)
    original_buffer = copy.deepcopy(original['dataset']['streaming']['buffer'])
    original_scheduler = copy.deepcopy(original['dataset']['streaming']['scheduler'])
    direct_buffer = copy.deepcopy(direct['dataset']['streaming']['buffer'])
    assert {key: type(value) for key, value in direct_buffer.items()
            if key.endswith('_bytes')} == {'size_bytes': str, 'est_ep_bytes': str}
    assert all(int(float(direct_buffer[key])) == int(float(original_buffer[key]))
               for key in ('size_bytes', 'est_ep_bytes'))
    original['dataset']['streaming'].pop('buffer')
    original['dataset']['streaming'].pop('scheduler')
    direct['dataset']['streaming'].pop('buffer')
    direct['dataset']['streaming'].pop('scheduler')
    assert direct == original
    assert direct_buffer == {
        **original_buffer,
        'backend': 'direct',
        'src_root': '${DATA_ROOT}',
    }
    assert direct_raw['dataset']['streaming']['scheduler'] == {
        **original_scheduler,
        'probe_workers': 24,
        'max_inflight': 64,
        'shared_leases': True,
        'warmup_resident_eps': 1,
    }
    resolved = substitute(direct_raw, variables)
    assert resolved['dataset']['streaming']['buffer']['src_root'] == '/deployment/data'
    assert resolved['dataset']['sources_include'] == variables['SOURCE_FILES']
    assert resolved['dataset']['streaming']['sources_include'] == variables['SOURCE_FILES']
    assert resolved['dataset']['av_sync']['source_anchor'] == variables['AV_SYNC_SOURCE_ANCHORS']
    resolved['dataset']['sources_include'] = [
        str(tmp_path / name) for name in ('first.yml', 'second.yml')
    ]
    resolved['dataset']['streaming']['sources_include'] = list(
        resolved['dataset']['sources_include']
    )
    prepared = tmp_path / 'prepared.yml'
    prepared.write_text(yaml.safe_dump(resolved, sort_keys=False))
    loaded, _ = _resolve_v2_dataset_config({'dataset_config_path': str(prepared)})
    assert loaded['dataset']['sources_include'] == resolved['dataset']['sources_include']
    assert loaded['dataset']['streaming']['sources_include'] == resolved['dataset']['sources_include']
    assert loaded['dataset']['av_sync']['source_anchor'] == variables['AV_SYNC_SOURCE_ANCHORS']


def test_public_vga_recipe_requires_in_order_streaming():
    config = yaml.safe_load(
        (ROOT / 'configs/models/vga/optimized_infra.yaml').read_text())
    assert config['data']['streaming_in_order'] is True


def test_direct_runtime_needs_no_juicefs_credentials(tmp_path, monkeypatch):
    for name in ('JFS_TOKEN', 'JFS_VOLUME', 'JFS_CACHE_GROUP', 'JFS_CONSOLE_URL',
                 'JFS_FUSE_ROOT', 'JFS_SDK_PATH'):
        monkeypatch.delenv(name, raising=False)
    data = tmp_path / 'data'
    data.mkdir()
    train = tmp_path / 'train.yml'
    train.write_text('data: {}\n')
    (tmp_path / 'data.yml').write_text(yaml.safe_dump({'dataset': {
        'dataset_type': 'streaming',
        'sources_include': ['sources/000.json'],
        'streaming': {'sources_include': ['sources/000.json'],
                      'buffer': {'backend': 'direct', 'src_root': str(data)}},
    }}))
    assert check_storage_backend(train) == 'direct'


def test_juicefs_credentials_are_required_only_for_that_backend(tmp_path, monkeypatch):
    train = tmp_path / 'train.yml'
    train.write_text('data: {}\n')
    (tmp_path / 'data.yml').write_text(yaml.safe_dump({'dataset': {
        'dataset_type': 'streaming',
        'streaming': {'buffer': {'backend': 'juicefs'}},
    }}))
    for name in ('JFS_TOKEN', 'JFS_VOLUME', 'JFS_CACHE_GROUP', 'JFS_CONSOLE_URL', 'JFS_FUSE_ROOT'):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(ValueError, match='JFS_TOKEN'):
        check_storage_backend(train)


def test_incompatible_public_juicefs_package_is_rejected(tmp_path, monkeypatch):
    train = tmp_path / 'train.yml'
    train.write_text('data: {}\n')
    (tmp_path / 'data.yml').write_text(yaml.safe_dump({'dataset': {
        'dataset_type': 'streaming',
        'streaming': {'buffer': {'backend': 'juicefs'}},
    }}))
    for name in ('JFS_TOKEN', 'JFS_VOLUME', 'JFS_CACHE_GROUP', 'JFS_CONSOLE_URL', 'JFS_FUSE_ROOT'):
        monkeypatch.setenv(name, 'unit-test-value')
    monkeypatch.setitem(sys.modules, 'juicefs', types.SimpleNamespace(Client=object))
    with pytest.raises(ValueError, match='Client.warmup'):
        check_storage_backend(train)


def test_enabled_metadata_alignment_requires_public_ffprobe(tmp_path, monkeypatch):
    train = tmp_path / 'train.yml'
    (tmp_path / 'data.yml').write_text(yaml.safe_dump({'dataset': {
        'dataset_type': 'indexed',
        'filters': [{'type': 'reject', 'params': {
            'check_metadata_frame_alignment': True,
        }}],
    }}))
    monkeypatch.setenv('FFPROBE', '/missing/public-ffprobe')
    with pytest.raises(ValueError, match='install FFmpeg or set FFPROBE'):
        check_storage_backend(train)
    monkeypatch.setattr(runtime.shutil, 'which', lambda executable: '/public/bin/ffprobe')
    assert check_storage_backend(train) is None


def test_disabled_metadata_alignment_needs_no_ffprobe(monkeypatch):
    monkeypatch.setattr(runtime.shutil, 'which', lambda executable: None)
    assert runtime.check_metadata_probe({'filters': [{'type': 'reject', 'params': {
        'check_frame_alignment': False,
        'check_metadata_frame_alignment': False,
    }}]}) is None
    assert runtime.check_metadata_probe({'filters': [{'type': 'reject', 'params': {
        'check_metadata_frame_alignment': True,
        'frame_alignment_backend': 'header',
    }}]}) is None


def test_metadata_probe_uses_ffprobe_override(monkeypatch):
    from types import SimpleNamespace
    from x2robot_dataset_v2.filters import _ffprobe

    commands = []

    def fake_probe(command, **kwargs):
        commands.append(command)
        return SimpleNamespace(returncode=0, stdout='100\n', stderr='')

    monkeypatch.setenv('FFPROBE', '/public/bin/ffprobe')
    monkeypatch.setattr(_ffprobe.shutil, 'which', lambda executable: executable)
    monkeypatch.setattr(_ffprobe.subprocess, 'run', fake_probe)
    assert _ffprobe.probe_metadata_frame_count('/data/episode/video.mp4') == 100
    assert _ffprobe.probe_frame_count('/data/episode/video.mp4') == 100
    assert [command[0] for command in commands] == ['/public/bin/ffprobe'] * 2
    assert any('stream=nb_frames' in command for command in commands)
    assert any('stream=nb_read_frames' in command for command in commands)
    monkeypatch.setattr(_ffprobe.shutil, 'which', lambda executable: None)
    with pytest.raises(_ffprobe.FFprobeNotFoundError, match='/public/bin/ffprobe'):
        _ffprobe.probe_metadata_frame_count('/data/episode/video.mp4')

#!/usr/bin/env python3
"""Validate only the storage backend selected by a prepared VGA recipe."""
import argparse
from pathlib import Path
import os
import shutil

import yaml


REQUIRED_JFS_ENV = (
    'JFS_TOKEN', 'JFS_VOLUME', 'JFS_CACHE_GROUP',
    'JFS_CONSOLE_URL', 'JFS_FUSE_ROOT',
)


def check_metadata_probe(dataset):
    """Preflight the executable used by an enabled ffprobe alignment filter."""
    for entry in dataset.get('filters', []):
        if entry.get('type') != 'reject':
            continue
        params = entry.get('params', {})
        enabled = (params.get('check_frame_alignment', False)
                   or params.get('check_metadata_frame_alignment', True))
        if enabled and params.get('frame_alignment_backend', 'ffprobe') == 'ffprobe':
            executable = os.environ.get('FFPROBE', 'ffprobe')
            if shutil.which(executable) is None:
                raise ValueError(
                    f'ffprobe is required by the frame-alignment filter; install FFmpeg '
                    f'or set FFPROBE (executable not found: {executable})'
                )
            return 'ffprobe'
    return None


def check_storage_backend(train_config):
    train_config = Path(train_config)
    data_config = train_config.with_name('data.yml')
    data = yaml.safe_load(data_config.read_text())['dataset']
    check_metadata_probe(data)
    if data.get('dataset_type') != 'streaming':
        return None
    buffer = data['streaming']['buffer']
    backend = buffer['backend']
    if backend == 'direct':
        root = Path(os.path.expandvars(str(buffer['src_root'])))
        if not root.is_absolute():
            raise ValueError('direct buffer.src_root must resolve to an absolute deployment mount')
        if not root.is_dir():
            raise ValueError(f'direct buffer.src_root is not a directory: {root}')
    elif backend == 'posix':
        for key in ('src_root', 'buffer_dir'):
            if not Path(os.path.expandvars(str(buffer[key]))).is_absolute():
                raise ValueError(f'posix buffer.{key} must resolve to an absolute deployment path')
    elif backend == 'juicefs':
        missing = [name for name in REQUIRED_JFS_ENV if not os.environ.get(name)]
        if missing:
            raise ValueError(f'JuiceFS backend requires environment variables: {missing}')
        try:
            from juicefs import Client
        except ImportError as exc:
            raise ValueError(
                'JuiceFS backend requires a compatible client with Client.warmup; '
                'the public direct backend needs no storage SDK'
            ) from exc
        if not callable(getattr(Client, 'warmup', None)):
            raise ValueError('The installed juicefs package has no Client.warmup API')
    else:
        raise ValueError(f'unsupported streaming backend: {backend!r}')
    return backend


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-config', required=True)
    args = parser.parse_args()
    try:
        check_storage_backend(args.train_config)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise SystemExit(f'VGA runtime check failed: {exc}')


if __name__ == '__main__':
    main()

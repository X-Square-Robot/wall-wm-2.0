"""Offline contracts for preparing the official public Wan2.2 assets."""
import sys
from types import SimpleNamespace

import pytest

from tools.download_weights import REPOSITORY, common_aliases, main


def assets(root):
    model = root / REPOSITORY
    (model / 'google/umt5-xxl').mkdir(parents=True)
    (model / 'Wan2.2_VAE.pth').write_bytes(b'fixture')
    (model / 'models_t5_umt5-xxl-enc-bf16.pth').write_bytes(b'fixture')
    (model / 'diffusion_pytorch_model.safetensors').write_bytes(b'fixture')
    return model


def test_aliases_are_relative_and_require_all_three_public_assets(tmp_path):
    model = assets(tmp_path)
    common_aliases(tmp_path)
    common = tmp_path / 'Wan-AI/Wan2.1-T2V-1.3B'
    for name in ('google', 'models_t5_umt5-xxl-enc-bf16.pth'):
        alias = common / name
        assert alias.is_symlink()
        assert not alias.readlink().is_absolute()
        assert alias.resolve() == (model / name).resolve()
    common_aliases(tmp_path)


def test_incomplete_download_does_not_create_shared_aliases(tmp_path):
    assets(tmp_path)
    (tmp_path / REPOSITORY / 'Wan2.2_VAE.pth').unlink()
    with pytest.raises(ValueError, match='Incomplete'):
        common_aliases(tmp_path)
    assert not (tmp_path / 'Wan-AI/Wan2.1-T2V-1.3B').exists()


def test_download_requires_immutable_revision_and_excludes_clip(tmp_path, monkeypatch):
    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        assets(tmp_path)

    monkeypatch.setitem(sys.modules, 'huggingface_hub', SimpleNamespace(snapshot_download=download))
    monkeypatch.setattr(sys, 'argv', ['download_weights.py', '--model-root', str(tmp_path)])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert calls == []
    revision = 'a' * 40
    monkeypatch.setattr(sys, 'argv', [
        'download_weights.py', '--model-root', str(tmp_path), '--revision', revision,
    ])
    main()
    assert len(calls) == 1
    call = calls[0]
    assert call['repo_id'] == REPOSITORY
    assert call['revision'] == revision
    assert call['local_dir'] == tmp_path / REPOSITORY
    assert set(call['allow_patterns']) == {
        'diffusion_pytorch_model*', 'config.json', 'google/*', 'google/**/*',
        'Wan2.2_VAE.pth', 'models_t5_umt5-xxl-enc-bf16.pth',
    }
    assert not any('clip' in pattern.lower() for pattern in call['allow_patterns'])

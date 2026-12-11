"""Public deployment paths for pretrained VAP assets."""

from pathlib import Path

import pytest

from wall_x.model.vap.runtime.backbone import (
    WAN22_TI2V_5B_ID,
    WAN22_TI2V_5B_TOKENIZER_FILES,
    WAN22_TI2V_5B_TOKENIZER_SUBDIR,
    wan22_5b_tokenizer_config,
)


def test_vap_tokenizer_requires_a_deployment_path(monkeypatch):
    monkeypatch.delenv("VAP_WAN22_TOKENIZER_PATH", raising=False)
    monkeypatch.delenv("WALLX_MODEL_ROOT", raising=False)
    with pytest.raises(ValueError, match="WALLX_MODEL_ROOT"):
        wan22_5b_tokenizer_config()


def test_vap_tokenizer_uses_explicit_deployment_path(tmp_path, monkeypatch):
    for name in WAN22_TI2V_5B_TOKENIZER_FILES:
        (tmp_path / name).touch()
    monkeypatch.setenv("VAP_WAN22_TOKENIZER_PATH", str(tmp_path))
    assert Path(wan22_5b_tokenizer_config().path) == tmp_path


def test_vap_tokenizer_resolves_under_model_root(tmp_path, monkeypatch):
    tokenizer_path = tmp_path / WAN22_TI2V_5B_ID / WAN22_TI2V_5B_TOKENIZER_SUBDIR
    tokenizer_path.mkdir(parents=True)
    for name in WAN22_TI2V_5B_TOKENIZER_FILES:
        (tokenizer_path / name).touch()
    monkeypatch.delenv("VAP_WAN22_TOKENIZER_PATH", raising=False)
    monkeypatch.setenv("WALLX_MODEL_ROOT", str(tmp_path))
    assert Path(wan22_5b_tokenizer_config().path) == tokenizer_path

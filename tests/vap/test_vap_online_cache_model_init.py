"""Same-Qwen model-only initialization must not weaken exact resume."""
import copy
import hashlib
import json

import pytest
import yaml

from wall_x.model.vap.runtime.text_conditioning import text_init_missing_keys
from wall_x.model.vap.model_init import configure_online_to_cache_model_init


def fixture(tmp_path, *, legacy_jinja=False):
    hashes = {name: hashlib.sha256(name.encode()).hexdigest() for name in (
        "config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors")}
    source_hashes = dict(hashes)
    if legacy_jinja:
        text = b"unused in plain text encoding"
        (tmp_path / "chat_template.jinja").write_bytes(text)
        source_hashes["chat_template.jinja"] = hashlib.sha256(text).hexdigest()
    source = dict(
        architecture_version="vap.qwen_joint_ivava.v2",
        text_injection_mode="joint_ivava_prefix", text_position_mode="negative_time_4d",
        action_expert_dim=1024, text_encoder_backend="qwen35_online",
        text_feature_hidden_dim=4096, text_feature_seq_len=512, text_projector_output_dim=3072,
        text_feature_cache_path=None, text_feature_cache_id=None,
        qwen35_model_id=hashlib.sha256(json.dumps(source_hashes, sort_keys=True).encode()).hexdigest(),
        qwen35_model_path=str(tmp_path), qwen35_text_recipe="plain_text_eos_last_hidden_v1",
        prompt_template="{instruction}",
    )
    (tmp_path / "model.safetensors").write_bytes(b"header fixture")
    (tmp_path / "config.yml").write_text(yaml.safe_dump({"model": source}))
    target = dict(source, text_encoder_backend="qwen35_cache", text_feature_cache_id="verified-id",
                  text_feature_cache_path="/cache.pt", qwen35_model_id=None)
    config = {"model": target, "checkpoint": {
        "resume_from": str(tmp_path / "model.safetensors"), "strict_model_load": True,
        "model_init_allowed_missing_keys": []}}
    metadata = dict(source_files_sha256=hashes, recipe=source["qwen35_text_recipe"],
                    prompt_template=source["prompt_template"])
    return config, metadata


@pytest.mark.parametrize("legacy_jinja", [False, True])
def test_strict_model_only_same_qwen(tmp_path, legacy_jinja):
    config, metadata = fixture(tmp_path, legacy_jinja=legacy_jinja)
    configure_online_to_cache_model_init(config, metadata)
    assert text_init_missing_keys(config) == []
    assert config["checkpoint"]["model_init_allowed_missing_keys"] == []


@pytest.mark.parametrize("key,value", [
    ("action_expert_dim", 1536), ("text_feature_hidden_dim", 1024),
    ("text_feature_seq_len", 256), ("text_projector_output_dim", 4096),
    ("text_position_mode", "different"), ("text_injection_mode", "different"),
    ("prompt_template", "Do {instruction}"), ("qwen35_truncation", "head"),
])
def test_rejects_changed_semantics(tmp_path, key, value):
    config, metadata = fixture(tmp_path)
    config["model"][key] = value
    with pytest.raises(ValueError):
        configure_online_to_cache_model_init(config, metadata)


def test_rejects_different_qwen_and_incomplete_provenance(tmp_path):
    config, metadata = fixture(tmp_path)
    bad = copy.deepcopy(metadata)
    bad["source_files_sha256"]["model.safetensors"] = "f" * 64
    with pytest.raises(ValueError, match="provenance differs"):
        configure_online_to_cache_model_init(config, bad)
    bad = copy.deepcopy(metadata)
    del bad["source_files_sha256"]
    with pytest.raises(ValueError, match="source file hashes"):
        configure_online_to_cache_model_init(config, bad)


@pytest.mark.parametrize("directory,strict", [(True, False), (True, True), (False, False)])
def test_exact_resume_is_not_backend_migration(tmp_path, directory, strict):
    config, metadata = fixture(tmp_path)
    configure_online_to_cache_model_init(config, metadata)
    if directory:
        config["checkpoint"]["resume_from"] = str(tmp_path)
    config["checkpoint"]["strict_model_load"] = strict
    with pytest.raises(ValueError, match="changed"):
        text_init_missing_keys(config)


def test_legacy_vap_not_relaxed(tmp_path):
    config, metadata = fixture(tmp_path)
    configure_online_to_cache_model_init(config, metadata)
    config["model"]["architecture_version"] = "vap.legacy"
    with pytest.raises(ValueError, match="changed"):
        text_init_missing_keys(config)


def test_same_cache_resume_still_pins_cache_id(tmp_path):
    config, metadata = fixture(tmp_path)
    configure_online_to_cache_model_init(config, metadata)
    (tmp_path / "config.yml").write_text(yaml.safe_dump(config))
    config["checkpoint"]["resume_from"] = str(tmp_path)
    config["checkpoint"]["strict_model_load"] = False
    assert text_init_missing_keys(config) == []
    config["model"]["text_feature_cache_id"] = "another-cache"
    with pytest.raises(ValueError, match="cache_id"):
        text_init_missing_keys(config)

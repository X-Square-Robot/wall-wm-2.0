"""Qwen3.5 materialization helpers for the opt-in VAP family."""

from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace

from wall_x.model.vap.runtime.qwen35_online import model_identity
from wall_x.model.vap.runtime.text_conditioning import (
    Qwen35TextCache,
    qwen35_recipe_for_truncation,
    qwen35_truncation_for_recipe,
    text_init_missing_keys,
    validate_text_config,
)


ARCHITECTURE = "vap.qwen_joint_ivava.v2"
CHECKPOINT_ARCHITECTURE_ALIASES = {"vapv2.qwen_joint_ivava.v2": ARCHITECTURE}


def validate_checkpoint_architecture(config: dict) -> None:
    """Do not silently reinterpret hybrid-v1/VAP weights as joint-v2."""
    resume = config.get("checkpoint", {}).get("resume_from")
    if not resume:
        return
    path = Path(resume)
    source_file = (path if path.is_dir() else path.parent) / "config.yml"
    if not source_file.is_file():
        raise FileNotFoundError(f"VAP checkpoint contract requires {source_file}")
    import yaml
    source = yaml.safe_load(source_file.read_text()).get("model", {})
    target = config["model"]
    source_architecture = source.get("architecture_version")
    source_architecture = CHECKPOINT_ARCHITECTURE_ALIASES.get(
        source_architecture, source_architecture
    )
    if source_architecture != target.get("architecture_version"):
        raise ValueError(
            "VAP checkpoint architecture_version differs; use fresh Wan initialization, not legacy resume"
        )
    for key in ("text_injection_mode", "text_position_mode", "action_expert_dim"):
        if source.get(key) != target.get(key):
            raise ValueError(f"VAP checkpoint {key} differs; use fresh Wan initialization, not legacy resume")


def _finish(config: dict) -> None:
    model = config.setdefault("model", {})
    validate_text_config(SimpleNamespace(**model))
    validate_checkpoint_architecture(config)
    checkpoint = config.setdefault("checkpoint", {})
    allowed = text_init_missing_keys(config)
    checkpoint["model_init_allowed_missing_keys"] = list(
        dict.fromkeys([*checkpoint.get("model_init_allowed_missing_keys", []), *allowed])
    )


def configure_qwen_v2_online(config: dict, path: str, *, seq_len=512, micro_batch=1,
                             truncation="none"):
    """Set an existing YAML dict to frozen-online-Qwen VAP semantics."""

    identity, hidden_dim = model_identity(path)
    model = config.setdefault("model", {})
    model.update(
        architecture_version="vap.qwen_joint_ivava.v2",
        text_injection_mode="joint_ivava_prefix",
        text_position_mode="negative_time_4d",
        action_expert_dim=1024,
        text_encoder_backend="qwen35_online",
        qwen35_model_path=str(path),
        qwen35_model_id=identity,
        qwen35_text_recipe=qwen35_recipe_for_truncation(truncation),
        qwen35_truncation=truncation,
        qwen35_encode_micro_batch=int(micro_batch),
        text_feature_hidden_dim=hidden_dim,
        text_feature_seq_len=int(seq_len),
        text_projector_output_dim=3072,
        text_feature_cache_path=None,
        text_feature_cache_id=None,
        text_feature_cache_online_fallback=False,
        use_qwen25=False,
        use_qwen35=False,
        qwen25_cascade_t5=False,
        qwen35_cascade_t5=False,
    )
    _finish(config)
    logging.info(
        "VAP online Qwen3.5 identity=%s hidden=%d seq_len=%d",
        identity,
        hidden_dim,
        seq_len,
    )


def configure_qwen_v2_cache(config: dict, path: str) -> None:
    """Set an existing YAML dict to frozen raw-cache VAP semantics."""

    cache = Qwen35TextCache(path)
    model = config.setdefault("model", {})
    model.update(
        architecture_version="vap.qwen_joint_ivava.v2",
        text_injection_mode="joint_ivava_prefix",
        text_position_mode="negative_time_4d",
        action_expert_dim=1024,
        text_encoder_backend="qwen35_cache",
        text_feature_cache_path=str(path),
        text_feature_cache_id=cache.cache_id,
        text_feature_hidden_dim=cache.hidden_dim,
        text_feature_seq_len=cache.seq_len,
        text_projector_output_dim=3072,
        qwen35_text_recipe=cache.metadata["recipe"],
        qwen35_truncation=qwen35_truncation_for_recipe(cache.metadata["recipe"]),
        text_feature_cache_online_fallback=False,
        use_qwen25=False,
        use_qwen35=False,
        qwen25_cascade_t5=False,
        qwen35_cascade_t5=False,
    )
    from .model_init import configure_online_to_cache_model_init
    configure_online_to_cache_model_init(config, cache.metadata)
    _finish(config)


__all__ = ["configure_qwen_v2_online", "configure_qwen_v2_cache"]

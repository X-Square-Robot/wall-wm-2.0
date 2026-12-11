"""Strict, model-only online-Qwen -> cached-Qwen initialization for joint-v2.

No tensor/key remapping or missing-key allowance. The raw text provider changes,
not the trainable projector or model architecture. Directory resumes stay strict.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ARCHITECTURE = "vap.qwen_joint_ivava.v2"


def _eligible(config: dict, source: dict) -> bool:
    checkpoint = config.get("checkpoint", {})
    path = Path(checkpoint.get("resume_from") or "")
    target = config["model"]
    return (
        checkpoint.get("strict_model_load") is True
        and path.suffix == ".safetensors" and path.is_file()
        and source.get("architecture_version") == ARCHITECTURE
        and target.get("architecture_version") == ARCHITECTURE
        and source.get("text_encoder_backend") == "qwen35_online"
        and target.get("text_encoder_backend") == "qwen35_cache"
    )


def validate_online_to_cache_model_init(config: dict, source: dict) -> bool:
    """Return True only for a verified model-only transition; otherwise decline."""
    if not _eligible(config, source):
        return False
    target = config["model"]
    for key in (
        "architecture_version", "text_injection_mode", "text_position_mode",
        "action_expert_dim", "text_feature_hidden_dim", "text_feature_seq_len",
        "text_projector_output_dim", "qwen35_model_id", "qwen35_text_recipe",
        "prompt_template",
    ):
        if source.get(key) is None or source.get(key) != target.get(key):
            raise ValueError(f"Online-to-cache model initialization differs: {key}")
    # Old checkpoints predate this field and used the no-truncation recipe.
    source_truncation = source.get("qwen35_truncation", "none")
    target_truncation = target.get("qwen35_truncation", "none")
    if source_truncation != target_truncation:
        raise ValueError("Online-to-cache model initialization differs: qwen35_truncation")
    recipes = {"none": "plain_text_eos_last_hidden_v1",
               "head": "plain_text_head_truncate_eos_last_hidden_v1"}
    if recipes.get(target_truncation) != target.get("qwen35_text_recipe"):
        raise ValueError("Online-to-cache model initialization: incompatible text recipe")
    if not target.get("text_feature_cache_id") or not target.get("text_feature_cache_path"):
        raise ValueError("Online-to-cache model initialization requires a verified cache")
    return True


def configure_online_to_cache_model_init(config: dict, metadata: dict) -> None:
    """Prove cache provenance before permitting the model-only backend change.

Older cache builders omit .jinja from provenance, but online model identities
include it. Only these unused plain-text chat templates may be supplemented from
the local model directory. Every cached weight/tokenizer digest remains intact;
the combined identity must exactly equal the source checkpoint's online identity.
"""
    checkpoint = config.get("checkpoint", {})
    resume = checkpoint.get("resume_from")
    if not resume or checkpoint.get("strict_model_load") is not True:
        return
    path = Path(resume)
    if path.suffix != ".safetensors" or not path.is_file():
        return
    import yaml
    source = yaml.safe_load((path.parent / "config.yml").read_text())["model"]
    if not _eligible(config, source):
        return
    target = config["model"]
    hashes = metadata.get("source_files_sha256")
    if not isinstance(hashes, dict) or not hashes:
        raise ValueError("Online-to-cache initialization requires cache source file hashes")
    if not {"config.json", "tokenizer_config.json", "tokenizer.json"} <= hashes.keys():
        raise ValueError("Cache provenance is missing Qwen config/tokenizer hashes")
    if not any(name.endswith(".safetensors") for name in hashes):
        raise ValueError("Cache provenance is missing Qwen weight hashes")
    for name, digest in hashes.items():
        if (Path(name).name != name or not isinstance(digest, str)
                or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest)):
            raise ValueError("Invalid Qwen cache provenance entry")
    hashes = dict(hashes)

    def identity():
        return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()

    if identity() != source.get("qwen35_model_id"):
        root = Path(target.get("qwen35_model_path") or source.get("qwen35_model_path") or "")
        for file in sorted(root.glob("*.jinja")):
            if file.name not in hashes and file.is_file():
                hashes[file.name] = hashlib.sha256(file.read_bytes()).hexdigest()
    if identity() != source.get("qwen35_model_id"):
        raise ValueError("Qwen cache provenance differs from checkpoint qwen35_model_id")
    if metadata.get("prompt_template") != target.get("prompt_template"):
        raise ValueError("Qwen cache prompt_template differs from target model")
    target["qwen35_model_id"] = identity()
    target["qwen35_text_recipe"] = metadata["recipe"]
    validate_online_to_cache_model_init(config, source)

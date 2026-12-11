"""Export an existing Wall-X checkpoint for Harrix serving.

The checkpoint carries a full Wall-X *training* config.  Harrix only needs a
small serving projection of it: model construction, task/action ABI, and the
Dataset V2 preprocessing contract.  Keeping that projection here prevents
training-only knobs (optimizer, logging, distributed setup, checkpoint
lifecycle, ...) from leaking into every checked-in serving regression config.
"""

from __future__ import annotations

import copy
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

TRAINING_CONFIG_FILENAME = "training_config.yml"

# ``InferConfig`` loads these sections through Wall-X's typed loader.  The
# other top-level sections are trainer/infrastructure concerns and must not be
# copied into a serving artifact.
_SERVING_ROOT_KEYS = ("model_type", "model", "task", "data")
_SERVING_DATA_KEYS = (
    # Dataset backend/path are still needed by the typed loader and PI0.5's
    # Torch ModelSpec loader.  The normalizer is consumed by Harrix's Qwen
    # normalizer bridge.
    "dataset_type",
    "dataset_config_path",
    "normalizer_config",
)
_SERVING_DATASET_KEYS = ("window", "processors")
_NORMALIZER_CLIP_DEFAULT = True

# The deployment already names the checkpoint root in ``serving.yml``.  These
# three training-schema leaves are therefore derived by Harrix from that root
# and must not freeze training-machine paths into the serving projection.
_SERVING_MODEL_PATH_KEYS = frozenset(
    {"config_path", "pretrained_path", "processor_path"}
)

_QWEN_MODEL_TYPES = frozenset({"qwen2_5", "qwen3_5"})

# These are the exact layouts used by the existing legacy Qwen2.5/Qwen3.5
# checkpoints.  A few legacy checkpoints serialized every mapping with YAML
# key sorting enabled; the explicit migration flag below may repair only this
# known key set.  Ordinary exports remain fail-closed.
_QWEN_ACTION_LAYOUT = (
    ("action_padding_left", 10),
    ("master_right_ee_cartesian_pos_relative", 3),
    ("master_right_ee_rotation_6D_relative", 6),
    ("master_right_gripper", 1),
    ("action_padding_tail", 6),
)
_QWEN_STATE_LAYOUT = (
    ("state_padding_left", 10),
    ("follow_right_position", 3),
    ("follow_right_ee_rotation_6D", 6),
    ("follow_right_gripper", 1),
    ("state_padding_tail", 6),
)
_LEGACY_SORTED_ACTION_KEYS = (
    "action_padding_left",
    "action_padding_tail",
    "master_right_ee_cartesian_pos_relative",
    "master_right_ee_rotation_6D_relative",
    "master_right_gripper",
)
_LEGACY_SORTED_STATE_KEYS = (
    "follow_right_ee_rotation_6D",
    "follow_right_gripper",
    "follow_right_position",
    "state_padding_left",
    "state_padding_tail",
)


class HarrixExportError(ValueError):
    """A checkpoint cannot be exported to Harrix's training-config input."""


def _load_yaml(path: Path, *, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise HarrixExportError(f"{label} does not exist: {path}")
    try:
        with path.open(encoding="utf-8") as stream:
            value = yaml.safe_load(stream)
    except (OSError, yaml.YAMLError) as exc:
        raise HarrixExportError(
            f"{label} cannot be read as YAML: {path}: {exc}"
        ) from exc
    if not isinstance(value, dict):
        raise HarrixExportError(f"{label} must contain a YAML mapping: {path}")
    return value


def _mapping(value: object, name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise HarrixExportError(f"{name} must be a mapping")
    return dict(value)


def _repair_known_sorted_layout(
    value: object,
    *,
    canonical: tuple[tuple[str, int], ...],
    sorted_keys: tuple[str, ...],
    name: str,
) -> dict[str, Any] | None:
    """Repair one exact legacy-sorted Qwen layout, if present."""
    if not isinstance(value, Mapping) or tuple(value) != sorted_keys:
        return None
    layout = dict(value)
    expected = dict(canonical)
    if layout != expected:
        raise HarrixExportError(f"{name} has unexpected widths for the legacy Qwen ABI")
    return expected


def _repair_legacy_sorted_qwen_layout(config: dict[str, Any]) -> None:
    """Restore the known Qwen ABI from a sorted legacy checkpoint."""
    task = _mapping(config.get("task"), "task")
    for key, canonical, sorted_keys in (
        ("dof_config", _QWEN_ACTION_LAYOUT, _LEGACY_SORTED_ACTION_KEYS),
        ("ar_dof_config", _QWEN_ACTION_LAYOUT, _LEGACY_SORTED_ACTION_KEYS),
        ("agent_pos_config", _QWEN_STATE_LAYOUT, _LEGACY_SORTED_STATE_KEYS),
    ):
        repaired = _repair_known_sorted_layout(
            task.get(key),
            canonical=canonical,
            sorted_keys=sorted_keys,
            name=f"task.{key}",
        )
        if repaired is not None:
            task[key] = repaired
    config["task"] = task

    data = _mapping(config.get("data"), "data")
    effective = _mapping(
        data.get("dataset_config_effective"), "data.dataset_config_effective"
    )
    dataset = _mapping(effective.get("dataset"), "dataset_config.dataset")
    processors = _mapping(dataset.get("processors"), "dataset.processors")
    action = _mapping(processors.get("action"), "dataset.processors.action")
    action_params = _mapping(action.get("params"), "action.params")
    for key, canonical, sorted_keys in (
        ("predict_action_keys", _QWEN_ACTION_LAYOUT, _LEGACY_SORTED_ACTION_KEYS),
        ("obs_action_keys", _QWEN_STATE_LAYOUT, _LEGACY_SORTED_STATE_KEYS),
    ):
        repaired = _repair_known_sorted_layout(
            action_params.get(key),
            canonical=canonical,
            sorted_keys=sorted_keys,
            name=f"action.params.{key}",
        )
        if repaired is not None:
            action_params[key] = repaired
    action["params"] = action_params
    processors["action"] = action
    dataset["processors"] = processors
    effective["dataset"] = dataset
    data["dataset_config_effective"] = effective
    config["data"] = data


def _text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise HarrixExportError(f"{name} must be a non-empty string")
    return value


def _boolean(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise HarrixExportError(f"{name} must be a boolean")
    return value


def _integer(value: object, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise HarrixExportError(f"{name} must be an integer >= {minimum}")
    return value


def _ordered_layout(value: object, name: str) -> dict[str, int]:
    layout = _mapping(value, name)
    if not layout:
        raise HarrixExportError(f"{name} must not be empty")
    keys = tuple(layout)
    if any(not isinstance(key, str) or not key for key in keys):
        raise HarrixExportError(f"{name} must contain non-empty string keys")
    left = tuple(key for key in keys if key.endswith("_padding_left"))
    tail = tuple(key for key in keys if key.endswith("_padding_tail"))
    if left and keys[: len(left)] != left:
        raise HarrixExportError(
            f"{name} does not preserve tensor ABI: left padding must be first; "
            f"got {keys}"
        )
    if tail and keys[-len(tail) :] != tail:
        raise HarrixExportError(
            f"{name} does not preserve tensor ABI: tail padding must be last; "
            f"got {keys}"
        )
    result = {}
    for key, width in layout.items():
        result[str(key)] = _integer(width, f"{name}.{key}", minimum=1)
    return result


def _assert_same_layout(declared: object, task_layout: dict[str, int], *, name: str):
    declared_layout = _ordered_layout(declared, name)
    if tuple(declared_layout.items()) != tuple(task_layout.items()):
        raise HarrixExportError(f"{name} disagrees with the task tensor ABI")


def _validate_model_and_rewrite_paths(
    config: dict[str, Any], checkpoint_dir: Path
) -> None:
    """Validate common model settings and local action-tokenizer assets."""
    model = _mapping(config.get("model"), "model")
    if model.get("backbone") is not None:
        _text(model.get("backbone"), "model.backbone")
    if model.get("attn_deterministic") is not None:
        _boolean(model.get("attn_deterministic"), "model.attn_deterministic")
    _boolean(model.get("use_ema"), "model.use_ema")

    # The three generic model paths are intentionally stripped from the
    # serving projection and are derived by Harrix from its checkpoint root.
    # Action-tokenizer paths are different: the QAct tokenizer mixin consumes
    # these leaves directly and has no generic checkpoint-root fallback, so a
    # complete checkpoint-local pair is rewritten here when it exists.
    action_tokenizer_type = model.get("action_tokenizer_type")
    if action_tokenizer_type is not None:
        _text(action_tokenizer_type, "model.action_tokenizer_type")
        action_tokenizer = checkpoint_dir / "action_tokenizer.pth"
        action_tokenizer_config = checkpoint_dir / "action_tokenizer_config"
        if action_tokenizer.is_file() and action_tokenizer_config.is_dir():
            model["action_tokenizer_checkpoint_path"] = str(action_tokenizer)
            model["action_tokenizer_config_dir"] = str(action_tokenizer_config)

    config["model"] = model


def _read_task_abi(
    config: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, int], dict[str, int]]:
    """Read the task's order-sensitive action and state tensor layouts."""
    task = _mapping(config.get("task"), "task")
    action_layout = _ordered_layout(task.get("dof_config"), "task.dof_config")
    state_layout = _ordered_layout(
        task.get("agent_pos_config"), "task.agent_pos_config"
    )
    ar_layout = task.get("ar_dof_config")
    if ar_layout is not None:
        ar_layout = _ordered_layout(ar_layout, "task.ar_dof_config")
        if tuple(ar_layout.items()) != tuple(action_layout.items()):
            raise HarrixExportError(
                "task.ar_dof_config disagrees with task.dof_config tensor ABI"
            )
    return task, action_layout, state_layout


def _assert_sequence_layout(
    declared: object,
    task_layout: dict[str, int],
    *,
    name: str,
    require_order: bool,
) -> None:
    """Compare list-style processor keys with a task mapping."""
    if not isinstance(declared, (list, tuple)) or not declared:
        raise HarrixExportError(f"{name} must be a non-empty key sequence")
    if any(not isinstance(key, str) or not key for key in declared):
        raise HarrixExportError(f"{name} must contain non-empty string keys")
    declared_keys = tuple(declared)
    task_keys = tuple(task_layout)
    if not require_order and len(declared_keys) != len(set(declared_keys)):
        raise HarrixExportError(f"{name} must not contain duplicate keys")
    mismatch = (
        declared_keys != task_keys
        if require_order
        else set(declared_keys) != set(task_keys)
    )
    if mismatch:
        raise HarrixExportError(f"{name} disagrees with the task tensor ABI")


def _validate_action_processor(
    processors: dict[str, Any],
    action_layout: dict[str, int],
    state_layout: dict[str, int],
) -> dict[str, Any]:
    """Check the action processor against the task tensor ABI."""
    action = _mapping(processors.get("action"), "dataset.processors.action")
    action_params = _mapping(action.get("params"), "action.params")
    _assert_same_layout(
        action_params.get("predict_action_keys"),
        action_layout,
        name="action.params.predict_action_keys",
    )
    _assert_same_layout(
        action_params.get("obs_action_keys"),
        state_layout,
        name="action.params.obs_action_keys",
    )
    return action_params


def _validate_pi05_action_processor(
    processors: dict[str, Any],
    action_layout: dict[str, int],
    state_layout: dict[str, int],
) -> dict[str, Any]:
    """Validate PI0.5's list-style action processor representation."""
    action = _mapping(processors.get("action"), "dataset.processors.action")
    action_params = _mapping(action.get("params"), "action.params")
    _assert_sequence_layout(
        action_params.get("predict_action_keys"),
        action_layout,
        name="action.params.predict_action_keys",
        require_order=True,
    )
    # PI0.5's proprio list is a named observation projection rather than the
    # padded flat tensor ABI; validate membership while accepting its legacy
    # historical ordering.
    _assert_sequence_layout(
        action_params.get("obs_action_keys"),
        state_layout,
        name="action.params.obs_action_keys",
        require_order=False,
    )
    return action_params


def _validate_horizons(
    task: dict[str, Any], window: dict[str, Any], text_params: dict[str, Any]
) -> None:
    """Ensure every action-chunk producer uses the same horizon."""
    horizons = {
        _integer(task.get("action_horizon"), "task.action_horizon", minimum=1),
        _integer(
            task.get("action_horizon_flow"),
            "task.action_horizon_flow",
            minimum=1,
        ),
        _integer(
            window.get("action_horizon"),
            "dataset.window.action_horizon",
            minimum=1,
        ),
    }
    text_horizon = text_params.get("action_chunk_size")
    if text_horizon is not None:
        horizons.add(_integer(text_horizon, "text.params.action_chunk_size", minimum=1))
    if len(horizons) != 1:
        raise HarrixExportError(
            "task, dataset window, and text processor action horizons disagree"
        )


def _validate_vision_processor(processors: dict[str, Any]) -> None:
    """Validate the vision preprocessing shape and pixel limits."""
    vision = _mapping(processors.get("vision"), "dataset.processors.vision")
    vision_params = _mapping(vision.get("params"), "vision.params")
    resolution = _mapping(vision_params.get("resolution"), "vision.params.resolution")
    if not resolution:
        raise HarrixExportError("vision.params.resolution must not be empty")
    for view, size in resolution.items():
        _integer(size, f"vision.params.resolution.{view}", minimum=1)
    _integer(vision_params.get("image_factor"), "vision.params.image_factor", minimum=1)
    min_pixels = _integer(
        vision_params.get("min_pixels"), "vision.params.min_pixels", minimum=1
    )
    max_pixels = _integer(
        vision_params.get("max_pixels"), "vision.params.max_pixels", minimum=1
    )
    if min_pixels > max_pixels:
        raise HarrixExportError("vision min_pixels must not exceed max_pixels")


def _validate_epilogue_processor(
    task: dict[str, Any], processors: dict[str, Any]
) -> dict[str, Any]:
    """Validate token/state preprocessing and RTC training options."""
    epilogue = _mapping(processors.get("epilogue"), "dataset.processors.epilogue")
    epilogue_params = _mapping(epilogue.get("params"), "epilogue.params")
    _integer(epilogue_params.get("state_bins"), "epilogue.params.state_bins", minimum=1)
    _integer(
        epilogue_params.get("max_seq_length"),
        "epilogue.params.max_seq_length",
        minimum=1,
    )
    padding_side = _text(
        epilogue_params.get("padding_side"), "epilogue.params.padding_side"
    )
    if padding_side not in {"left", "right"}:
        raise HarrixExportError("epilogue.params.padding_side must be left or right")
    task_state_string = _boolean(
        task.get("use_state_string_representation"),
        "task.use_state_string_representation",
    )
    if task_state_string != _boolean(
        epilogue_params.get("use_state_string_representation"),
        "epilogue.params.use_state_string_representation",
    ):
        raise HarrixExportError(
            "task and effective dataset disagree on state string representation"
        )
    _validate_rtc(epilogue_params)
    return epilogue_params


def _validate_pi05_epilogue(task: dict[str, Any], processors: dict[str, Any]) -> None:
    """Validate PI0.5's compact ``pi0`` epilogue configuration."""
    epilogue = _mapping(processors.get("epilogue"), "dataset.processors.epilogue")
    if epilogue.get("type") != "pi0":
        raise HarrixExportError("PI0.5 requires a dataset epilogue of type 'pi0'")
    params = _mapping(epilogue.get("params"), "epilogue.params")
    if params.get("pi05") is not True:
        raise HarrixExportError("PI0.5 epilogue.params.pi05 must be true")
    _integer(params.get("max_token_len"), "epilogue.params.max_token_len", minimum=1)
    _text(params.get("sp_tokenizer_path"), "epilogue.params.sp_tokenizer_path")
    task_state_string = _boolean(
        task.get("use_state_string_representation"),
        "task.use_state_string_representation",
    )
    if task_state_string != _boolean(
        params.get("use_state_string_representation"),
        "epilogue.params.use_state_string_representation",
    ):
        raise HarrixExportError(
            "task and effective dataset disagree on state string representation"
        )


def _validate_rtc(epilogue_params: dict[str, Any]) -> None:
    """Validate the RTC and token-level sampling knobs."""
    rtc_train = _mapping(epilogue_params.get("rtc_train"), "rtc_train")
    _boolean(rtc_train.get("enabled"), "rtc_train.enabled")
    probability = rtc_train.get("prob")
    if (
        isinstance(probability, bool)
        or not isinstance(probability, (int, float))
        or not 0 <= probability <= 1
    ):
        raise HarrixExportError("rtc_train.prob must be a number in [0, 1]")
    _integer(rtc_train.get("max_delay"), "rtc_train.max_delay")
    _integer(rtc_train.get("rope_gap"), "rtc_train.rope_gap")
    _mapping(
        epilogue_params.get("rtc_random_prefix_mask"),
        "rtc_random_prefix_mask",
    )
    _boolean(
        epilogue_params.get("use_per_token_tau"),
        "epilogue.params.use_per_token_tau",
    )


def _validate_normalizer(
    data: dict[str, Any], action_params: dict[str, Any], checkpoint_dir: Path
) -> None:
    """Check runtime/effective normalizer parity and rewrite local stats."""
    effective_normalizer = _mapping(
        action_params.get("normalizer_config"), "action.params.normalizer_config"
    )
    runtime_normalizer = _mapping(
        data.get("normalizer_config"), "data.normalizer_config"
    )
    for field in ("min_key", "delta_key", "clip"):
        runtime_has = field in runtime_normalizer
        effective_has = field in effective_normalizer
        if field == "clip":
            # Wall-X's normalizer defaults an omitted clip flag to True.  Make
            # that default explicit on both sides so a missing field is only
            # equivalent to an explicit value when it has the same semantics.
            runtime_clip = (
                _boolean(
                    runtime_normalizer[field],
                    "data.normalizer_config.clip",
                )
                if runtime_has
                else _NORMALIZER_CLIP_DEFAULT
            )
            effective_clip = (
                _boolean(
                    effective_normalizer[field],
                    "action.params.normalizer_config.clip",
                )
                if effective_has
                else _NORMALIZER_CLIP_DEFAULT
            )
            if runtime_clip != effective_clip:
                raise HarrixExportError(
                    "data.normalizer_config.clip disagrees with the effective "
                    "dataset action processor"
                )
            continue
        if field in ("min_key", "delta_key") and not (runtime_has and effective_has):
            raise HarrixExportError(
                f"normalizer field {field!r} is missing from runtime/effective config"
            )
        if runtime_normalizer.get(field) != effective_normalizer.get(field):
            raise HarrixExportError(
                f"data.normalizer_config.{field} disagrees with the effective "
                "dataset action processor"
            )
    runtime_stats = _text(
        runtime_normalizer.get("customized_action_statistic_dof"),
        "data.normalizer_config.customized_action_statistic_dof",
    )
    effective_stats = _text(
        effective_normalizer.get("stats_file"),
        "action.params.normalizer_config.stats_file",
    )
    if runtime_stats != effective_stats:
        raise HarrixExportError(
            "runtime and effective dataset action statistics paths disagree"
        )
    if (checkpoint_dir / "action_stats.json").is_file():
        stats_path = str(checkpoint_dir / "action_stats.json")
        runtime_normalizer["customized_action_statistic_dof"] = stats_path
        effective_normalizer["stats_file"] = stats_path
    action_params["normalizer_config"] = effective_normalizer
    data["normalizer_config"] = runtime_normalizer


def _validate_qwen_dataset_and_rewrite_paths(
    config: dict[str, Any],
    task: dict[str, Any],
    action_layout: dict[str, int],
    state_layout: dict[str, int],
    checkpoint_dir: Path,
) -> None:
    """Validate Dataset V2 preprocessing and rewrite existing local assets."""
    data = _mapping(config.get("data"), "data")
    effective = _mapping(
        data.get("dataset_config_effective"), "data.dataset_config_effective"
    )
    dataset = _mapping(effective.get("dataset"), "dataset_config.dataset")
    window = _mapping(dataset.get("window"), "dataset.window")
    processors = _mapping(dataset.get("processors"), "dataset.processors")
    action_params = _validate_action_processor(processors, action_layout, state_layout)
    text = _mapping(processors.get("text"), "dataset.processors.text")
    text_params = _mapping(text.get("params"), "text.params")
    _validate_horizons(task, window, text_params)
    _validate_vision_processor(processors)
    epilogue_params = _validate_epilogue_processor(task, processors)
    _validate_normalizer(data, action_params, checkpoint_dir)

    action = _mapping(processors.get("action"), "dataset.processors.action")
    action["params"] = action_params
    processors["action"] = action
    epilogue = _mapping(processors.get("epilogue"), "dataset.processors.epilogue")
    epilogue["params"] = epilogue_params
    processors["epilogue"] = epilogue
    _write_dataset_paths(config, data, effective, dataset, processors, checkpoint_dir)


def _validate_pi05(config: dict[str, Any], checkpoint_dir: Path) -> None:
    """Validate a PI0.5 checkpoint without applying Qwen-only assumptions."""
    model = _mapping(config.get("model"), "model")
    if model.get("pi05") is not True:
        raise HarrixExportError("PI0.5 checkpoint requires model.pi05=true")
    task, action_layout, state_layout = _read_task_abi(config)
    data = _mapping(config.get("data"), "data")
    effective = _mapping(
        data.get("dataset_config_effective"), "data.dataset_config_effective"
    )
    dataset = _mapping(effective.get("dataset"), "dataset_config.dataset")
    window = _mapping(dataset.get("window"), "dataset.window")
    processors = _mapping(dataset.get("processors"), "dataset.processors")
    action_params = _validate_pi05_action_processor(
        processors, action_layout, state_layout
    )
    text = _mapping(processors.get("text"), "dataset.processors.text")
    text_params = _mapping(text.get("params"), "text.params")
    _validate_horizons(task, window, text_params)
    _validate_vision_processor(processors)
    _validate_pi05_epilogue(task, processors)
    _validate_normalizer(data, action_params, checkpoint_dir)
    action = _mapping(processors.get("action"), "dataset.processors.action")
    action["params"] = action_params
    processors["action"] = action
    _write_dataset_paths(config, data, effective, dataset, processors, checkpoint_dir)


def _write_dataset_paths(
    config: dict[str, Any],
    data: dict[str, Any],
    effective: dict[str, Any],
    dataset: dict[str, Any],
    processors: dict[str, Any],
    checkpoint_dir: Path,
) -> None:
    """Write validated dataset copies back and overlay existing local assets."""
    action = _mapping(processors.get("action"), "dataset.processors.action")
    action_params = _mapping(action.get("params"), "action.params")
    action["params"] = action_params
    processors["action"] = action
    if (checkpoint_dir / "preprocessor_config.json").is_file():
        epilogue = _mapping(processors.get("epilogue"), "dataset.processors.epilogue")
        epilogue_params = _mapping(epilogue.get("params"), "epilogue.params")
        epilogue_params["processor_path"] = str(checkpoint_dir)
        epilogue["params"] = epilogue_params
        processors["epilogue"] = epilogue
    dataset["processors"] = processors
    effective["dataset"] = dataset
    data["dataset_config_effective"] = effective
    config["data"] = data


def _validate_qwen(config: dict[str, Any], checkpoint_dir: Path) -> None:
    """Validate Qwen2.5/Qwen3.5's padded action and rich epilogue contract."""
    model = _mapping(config.get("model"), "model")
    _text(model.get("backbone"), "model.backbone")
    special_tokens = model.get("new_special_tokens")
    if special_tokens is not None and (
        not isinstance(special_tokens, list)
        or any(not isinstance(token, str) or not token for token in special_tokens)
    ):
        raise HarrixExportError("model.new_special_tokens must be a list of strings")
    task, action_layout, state_layout = _read_task_abi(config)
    if (
        config.get("model_type") in _QWEN_MODEL_TYPES
        and task.get("ar_dof_config") is None
    ):
        raise HarrixExportError("Qwen checkpoint requires task.ar_dof_config")
    _validate_qwen_dataset_and_rewrite_paths(
        config, task, action_layout, state_layout, checkpoint_dir
    )


def _project_serving_config(config: dict[str, Any]) -> dict[str, Any]:
    """Return the minimal Wall-X schema consumed by Harrix.

    Validation intentionally runs on the complete checkpoint config first so
    missing or contradictory training-time facts still fail closed.  Only
    after that do we project the validated facts into the serving artifact.
    In particular, ``dataset_config_effective`` is reduced to the Dataset V2
    ``window`` and ``processors`` sections: sampler/filter/catalog settings
    affect training data selection, not online preprocessing.
    """
    model = _mapping(config.get("model"), "model")
    task = _mapping(config.get("task"), "task")
    data = _mapping(config.get("data"), "data")
    effective = _mapping(
        data.get("dataset_config_effective"), "data.dataset_config_effective"
    )
    dataset = _mapping(effective.get("dataset"), "dataset_config.dataset")

    missing_data = [key for key in _SERVING_DATA_KEYS if key not in data]
    if missing_data:
        raise HarrixExportError(f"data is missing serving fields: {missing_data}")
    serving_data = {key: copy.deepcopy(data[key]) for key in _SERVING_DATA_KEYS}
    serving_dataset = {
        key: copy.deepcopy(dataset[key])
        for key in _SERVING_DATASET_KEYS
        if key in dataset
    }
    if set(serving_dataset) != set(_SERVING_DATASET_KEYS):
        missing = [key for key in _SERVING_DATASET_KEYS if key not in serving_dataset]
        raise HarrixExportError(
            "data.dataset_config_effective.dataset is missing serving sections: "
            f"{missing}"
        )
    serving_data["dataset_config_effective"] = {"dataset": serving_dataset}

    serving_model = {
        key: copy.deepcopy(value)
        for key, value in model.items()
        if key not in _SERVING_MODEL_PATH_KEYS
    }
    serving_sections = {
        "model_type": config["model_type"],
        "model": serving_model,
        "task": copy.deepcopy(task),
        "data": serving_data,
    }
    return {key: serving_sections[key] for key in _SERVING_ROOT_KEYS}


_FAMILY_VALIDATORS = {
    "pi05": _validate_pi05,
    **{model_type: _validate_qwen for model_type in sorted(_QWEN_MODEL_TYPES)},
}


def build_harrix_training_config(
    checkpoint_path: str | os.PathLike[str],
    *,
    allow_legacy_sorted_abi: bool = False,
    serving_dataset_config_path: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Build Harrix config by validating independent serving config modules.

    ``allow_legacy_sorted_abi`` is an explicit opt-in repair for the known
    sorted legacy Qwen ABI; ordinary exports remain fail-closed.

    ``serving_dataset_config_path`` is an explicit deployment-side override
    for checkpoints whose training ``data.dataset_config_path`` is not the
    Dataset V2 YAML mounted by Harrix (PI0.5 Torch is one such case).  The
    override is deliberately opt-in; otherwise the checkpoint declaration is
    preserved exactly as before.
    """

    checkpoint_dir = Path(checkpoint_path).resolve()
    if not checkpoint_dir.is_dir():
        raise HarrixExportError(
            f"checkpoint directory does not exist: {checkpoint_dir}"
        )
    config = copy.deepcopy(
        _load_yaml(checkpoint_dir / "config.yml", label="checkpoint config")
    )
    model_type = config.get("model_type")
    if not isinstance(model_type, str):
        raise HarrixExportError(
            f"model_type must be a non-empty string; got {model_type!r}"
        )
    validator = _FAMILY_VALIDATORS.get(model_type)
    if validator is None:
        raise HarrixExportError(
            "Harrix export does not support model_type="
            f"{model_type!r}; supported families: {', '.join(_FAMILY_VALIDATORS)}"
        )

    if allow_legacy_sorted_abi and model_type in _QWEN_MODEL_TYPES:
        _repair_legacy_sorted_qwen_layout(config)

    # Keep each serving concern independently auditable. The exporter never
    # reconstructs values from a launcher recipe or typed defaults.
    _validate_model_and_rewrite_paths(config, checkpoint_dir)
    validator(config, checkpoint_dir)
    if serving_dataset_config_path is not None:
        dataset_path = Path(serving_dataset_config_path).resolve()
        _load_yaml(dataset_path, label="serving dataset config")
        data = _mapping(config.get("data"), "data")
        data["dataset_config_path"] = str(dataset_path)
        config["data"] = data
    return _project_serving_config(config)


def export_to_harrix(
    checkpoint_path: str | os.PathLike[str],
    *,
    output_path: str | os.PathLike[str] | None = None,
    allow_legacy_sorted_abi: bool = False,
    serving_dataset_config_path: str | os.PathLike[str] | None = None,
) -> str:
    """Atomically write a Harrix-consumable ``training_config.yml``."""

    checkpoint_dir = Path(checkpoint_path).resolve()
    output = (
        Path(output_path).resolve()
        if output_path is not None
        else checkpoint_dir / TRAINING_CONFIG_FILENAME
    )
    config = build_harrix_training_config(
        checkpoint_dir,
        allow_legacy_sorted_abi=allow_legacy_sorted_abi,
        serving_dataset_config_path=serving_dataset_config_path,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        yaml.safe_dump(
            config,
            stream,
            sort_keys=False,
            allow_unicode=True,
            default_flow_style=False,
        )
    try:
        reloaded = _load_yaml(temporary, label="generated Harrix training config")
        if reloaded != config:
            raise HarrixExportError(
                "generated Harrix training config changed after YAML reload"
            )
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    os.replace(temporary, output)
    return str(output)


__all__ = [
    "TRAINING_CONFIG_FILENAME",
    "HarrixExportError",
    "build_harrix_training_config",
    "export_to_harrix",
]

from __future__ import annotations

import dataclasses
import logging
import os
from dataclasses import dataclass, field
from typing import Any

import yaml

from harrix.utils.config_paths import candidate_paths, resolve_config_path
from x2robot_utils.constants.registry import REGISTRY_DEFAULT, default_dataset_type

try:
    # qwen_vl_utils < 0.0.14: pixel-based constants exported directly.
    from qwen_vl_utils.vision_process import IMAGE_FACTOR, MAX_PIXELS, MIN_PIXELS
except ImportError:
    # qwen_vl_utils >= 0.0.14 dropped the pixel-based constants for a token-based
    # API. Re-derive the Qwen2-VL values so behaviour is unchanged across versions.
    from qwen_vl_utils.vision_process import (
        IMAGE_MAX_TOKEN_NUM,
        IMAGE_MIN_TOKEN_NUM,
        SPATIAL_MERGE_SIZE,
    )

    _PATCH_SIZE = 14  # Qwen2-VL vision patch size
    IMAGE_FACTOR = _PATCH_SIZE * SPATIAL_MERGE_SIZE  # 28
    MIN_PIXELS = IMAGE_MIN_TOKEN_NUM * IMAGE_FACTOR**2  # 4 * 28 * 28
    MAX_PIXELS = IMAGE_MAX_TOKEN_NUM * IMAGE_FACTOR**2  # 16384 * 28 * 28

logger = logging.getLogger(__name__)


def get_wallx_rtc_rope_gap(train_config: dict[str, Any]) -> int:
    """Read the Wall-X RTC RoPE gap from supported training config layouts."""

    candidates = [
        train_config.get("rtc_rope_gap"),
        (train_config.get("rtc_train") or {}).get("rope_gap"),
    ]
    data = train_config.get("data") or {}
    candidates.extend(
        [
            data.get("rtc_rope_gap"),
            (data.get("rtc_train") or {}).get("rope_gap"),
        ]
    )
    epilogue = train_config.get("epilogue") or data.get("epilogue") or {}
    params = epilogue.get("params") or {}
    candidates.append((params.get("rtc_train") or {}).get("rope_gap"))
    for value in candidates:
        if value is not None:
            return max(0, int(value))
    return 0


def _overwrite_from(target: dict, source: dict, keys) -> None:
    """Copy present values from ``source`` onto ``target``, replacing existing ones."""

    for key in keys:
        value = source.get(key)
        if value is not None:
            target[key] = value


@dataclass
class InferenceDataConfig:
    """Minimal data config needed by online inference.

    Serving does not build datasets, so it should not require closed-source
    data backends just to read image resize settings from a checkpoint yaml.
    """

    resolution: dict[str, int] = field(default_factory=dict)
    model_type: str = "qwen2_5"
    max_pixels: int = MAX_PIXELS
    min_pixels: int = MIN_PIXELS
    image_factor: int = IMAGE_FACTOR
    use_relative_action: bool = False
    predict_action_keys: list[str] = field(default_factory=list)
    obs_action_keys: list[str] = field(default_factory=list)
    # Dataset V2 (x2robot_v2) prompt/tokenization settings. Inference has to
    # reproduce the checkpoint's text template and sequence layout exactly, so
    # these are lifted from the dataset config rather than guessed. They stay
    # at their defaults for x2robot_v1 / lerobot checkpoints, which do not have
    # a Dataset V2 processor stack.
    max_seq_length: int | None = None
    padding_side: str = "left"
    state_bins: int = 256
    use_state_string_representation: bool = False
    text_processor_type: str = ""
    text_processor_params: dict[str, Any] = field(default_factory=dict)

    def __getitem__(self, key: str) -> Any:
        if not hasattr(self, key):
            raise KeyError(key)
        return getattr(self, key)


class InferConfig:
    def __init__(
        self,
        checkpoint_path: str | None = None,
        train_config_path: str | None = None,
        action_horizon: (
            int | None
        ) = None,  # defaults to the flow horizon from the training config
        delta_action: bool = True,
        action_dim: int | None = None,
        ar_action_dim: int | None = None,
        model_device: str = "cuda:0",
        num_inference_timesteps: int | None = None,
        # Let engines that support CUDA graphs choose a default.
        enable_cuda_graph: bool | None = None,
        # Normalizer dataset key; when omitted, the domain registry's
        # default_dataset_type is used.
        norm_key: str | None = REGISTRY_DEFAULT,
        # Optional end_effector_type for x2robot_v2 ckpts whose normalizer is keyed
        # by the composite "dataset_type/ee_type". When set, the normalizer key is resolved as
        # make_norm_key(norm_key, end_effector_type). Leave None for a single /
        # auto-resolvable end_effector_type or for lerobot / x2robot_v1.
        end_effector_type: str | None = None,
        cam_names: list[str] = ["face_view", "left_wrist_view", "right_wrist_view"],
        model_type: str = "wallx",  # ["wallx", "vga"]
    ):
        # private attributes for storing paths
        assert checkpoint_path is not None
        self._checkpoint_path = checkpoint_path
        if os.path.exists(os.path.join(checkpoint_path, "normalizer_action.pth")):
            self.normalizer_action_path = os.path.join(
                checkpoint_path, "normalizer_action.pth"
            )
        if os.path.exists(os.path.join(checkpoint_path, "normalizer_propri.pth")):
            self.normalizer_propri_path = os.path.join(
                checkpoint_path, "normalizer_propri.pth"
            )

        self._action_horizon = action_horizon
        self.delta_action = bool(delta_action)
        self._action_dim = action_dim  # defaults to the dof_config in the train config
        self.ar_action_dim = (
            ar_action_dim  # defaults to the ar_dof_config in the train config
        )
        self.model_device = model_device
        self.num_inference_timesteps = (
            10 if num_inference_timesteps is None else num_inference_timesteps
        )
        self.enable_cuda_graph = enable_cuda_graph
        self.model_type = model_type  # ["wallx", "vga"]
        # initialize config objects
        # cfg: typed TrainConfig, the single source of truth (same contract
        # as VGAInferConfig -- VGATorchExecutor reads config.cfg.task/.model).
        self.cfg = None
        self.train_config: dict = {}
        self.model_config = None
        self.data_config = None
        if norm_key is REGISTRY_DEFAULT:
            norm_key = default_dataset_type()
        self.norm_key = norm_key
        self.end_effector_type = end_effector_type
        self.cam_names = cam_names
        # load all configs
        self._load_all_configs(train_config_path)

    @property
    def checkpoint_path(self) -> str | None:
        return self._checkpoint_path

    @checkpoint_path.setter
    def checkpoint_path(self, value: str | None):
        """Reload all configs when checkpoint_path is updated."""
        if self._checkpoint_path != value:
            self._checkpoint_path = value
            self._load_all_configs()

    @property
    def action_horizon(self) -> int:
        return self._action_horizon

    @action_horizon.setter
    def action_horizon(self, value: int):
        self._action_horizon = value

    @property
    def action_dim(self) -> int | None:
        return self._action_dim

    @action_dim.setter
    def action_dim(self, value: int | None):
        self._action_dim = value

    @property
    def ar_action_dim(self) -> int | None:
        return self._ar_action_dim

    @ar_action_dim.setter
    def ar_action_dim(self, value: int | None):
        self._ar_action_dim = value

    def _load_all_configs(self, train_config_path=None):
        """Unified entry point for loading all configs."""
        self._load_train_config(train_config_path)
        if self.model_type != "vga":
            self._load_model_config_for_wallx()
        self._load_data_config()

        # update action_horizon and action_dim (if needed)
        if self._action_horizon is None:
            data = self.train_config.get("data", {})
            self._action_horizon = data.get(
                "action_horizon_flow",
                self.train_config.get("action_horizon_flow", 32),
            )
        assert self._action_horizon is not None and self._action_horizon > 0

        if self._action_dim is None:
            dof_config = self.train_config.get("dof_config") or self.train_config.get(
                "data", {}
            ).get("dof_config", {})
            self._action_dim = sum(dof_config.values())

        if self._ar_action_dim is None:
            self._ar_action_dim = sum(
                (self.cfg.task.ar_dof_config or {}).values()
            )

    def _load_train_config(self, train_config_path):
        """Load through the single wall_x loader (same contract as VGAInferConfig).

        ``self.cfg`` is the typed TrainConfig (schema-validated, checkpoint
        processor/tokenizer overlays applied, data backend registered);
        ``self.train_config`` is its dict view with the full task contract
        spread at the top level (training-side ``build_data_loader_dict``
        shape), kept for the legacy dict consumers in the serving stack.
        """
        from wall_x.config.loader import dump_config, load_train_config_from_checkpoint

        self.cfg = load_train_config_from_checkpoint(
            self._checkpoint_path, train_config_path
        )
        self.train_config = dump_config(self.cfg)
        self.train_config.update(dataclasses.asdict(self.cfg.task))

        self._normalize_refactor_train_config_for_inference()

    def _normalize_refactor_train_config_for_inference(self) -> None:
        """Expose refactor-schema fields expected by the legacy infer stack."""
        model = self.train_config.get("model") or {}
        for key in (
            "processor_path",
            "pretrained_path",
            "action_tokenizer_type",
            "action_tokenizer_path",
            "action_tokenizer_checkpoint_path",
            "action_tokenizer_config_dir",
            "attn_deterministic",
            "flow_loss_weight",
            "use_ema",
        ):
            if key in model and self.train_config.get(key) is None:
                self.train_config[key] = model[key]
        if (
            self.train_config.get("qwen_vl_act_config_path") is None
            and model.get("config_path") is not None
        ):
            self.train_config["qwen_vl_act_config_path"] = model["config_path"]

        # Mirror task keys into data: (training-side build_data_loader_dict
        # shape) -- update_model_config reads e.g. data.action_horizon_flow /
        # data.use_state_string_representation.
        data = self.train_config.setdefault("data", {})
        for key in (
            "dof_config",
            "agent_pos_config",
            "action_horizon",
            "action_horizon_flow",
            "ar_dof_config",
            "use_state_string_representation",
        ):
            value = self.train_config.get(key)
            if value is not None:
                data.setdefault(key, value)

        self._normalize_dataset_config_for_inference(data)

    def _resolve_dataset_config(self, data: dict[str, Any]) -> dict[str, Any] | None:
        """Return the dataset config that training actually used.

        Preference order, and why:

        1. ``data.dataset_config_effective`` — the snapshot the trainer embedded
           in the checkpoint. It needs no filesystem lookup, so it survives a
           different machine, a different checkout and any working directory.
        2. The same key read straight out of ``<checkpoint>/config.yml``, in
           case the typed round-trip through wall-x dropped it.
        3. ``dataset_config_path`` on disk. Checkpoints written by wall-x carry
           a *repository-relative* path here, so resolve it against the
           checkpoint directory and the working directory as well as verbatim.

        Returns None when none of those yields a config; the caller keeps the
        training-config defaults and the Dataset V2 consumers fail loudly on the
        fields they require.
        """

        embedded = data.get("dataset_config_effective")
        if isinstance(embedded, dict) and embedded:
            return embedded

        raw_config = os.path.join(self._checkpoint_path or "", "config.yml")
        if os.path.isfile(raw_config):
            try:
                with open(raw_config, "r", encoding="utf-8") as handle:
                    raw = yaml.safe_load(handle) or {}
            except Exception as error:  # unreadable checkpoint config
                logger.warning(
                    "[InferConfig] Failed to read %s: %s", raw_config, error
                )
                raw = {}
            embedded = (raw.get("data") or {}).get("dataset_config_effective")
            if isinstance(embedded, dict) and embedded:
                return embedded

        dataset_config_path = data.get("dataset_config_path")
        if not dataset_config_path:
            return None
        # A config may name a file this repo ships, by its repo-relative path;
        # candidate_paths puts the harrix checkout ahead of the process cwd,
        # which by this point is log_dir or the RoboTwin tree, not the launcher's.
        attempted = [
            dataset_config_path,
            os.path.join(self._checkpoint_path or "", dataset_config_path),
            *candidate_paths(dataset_config_path),
        ]
        for candidate in attempted:
            if not os.path.isfile(candidate):
                continue
            try:
                with open(candidate, "r", encoding="utf-8") as handle:
                    return yaml.safe_load(handle) or {}
            except Exception as error:
                logger.warning(
                    "[InferConfig] Failed to load dataset_config_path=%s: %s",
                    candidate,
                    error,
                )
                return None
        logger.warning(
            "[InferConfig] dataset_config_path=%r is set but was not found, and "
            "the checkpoint carries no dataset_config_effective; training-time "
            "preprocessing settings (resolution, max_seq_length, ...) fall back "
            "to config defaults. Tried: %s",
            dataset_config_path,
            attempted,
        )
        return None

    def _normalize_dataset_config_for_inference(self, data: dict[str, Any]) -> None:
        dataset_config = self._resolve_dataset_config(data)
        if not dataset_config:
            return

        dataset = dataset_config.get("dataset") or {}
        window = dataset.get("window") or {}
        if window.get("action_horizon") is not None:
            data.setdefault("action_horizon", window["action_horizon"])
            data.setdefault("action_horizon_flow", window["action_horizon"])
            self.train_config.setdefault("action_horizon", window["action_horizon"])
            self.train_config.setdefault(
                "action_horizon_flow", window["action_horizon"]
            )
        if window.get("action_horizon_ar") is not None:
            data.setdefault("action_horizon_ar", window["action_horizon_ar"])

        processors = dataset.get("processors") or {}
        vision_params = (processors.get("vision") or {}).get("params") or {}
        # Overwrite rather than setdefault: these describe what training did, so
        # the dataset config is authoritative over the train-config defaults.
        # setdefault silently lost every one of them, because wall-x's DataConfig
        # dataclass always supplies a value (resolution defaults to 256 while
        # Dataset V2 trained at 224), so the key was never absent.
        _overwrite_from(
            data,
            vision_params,
            ("resolution", "image_factor", "min_pixels", "max_pixels"),
        )

        action_params = (processors.get("action") or {}).get("params") or {}
        if action_params.get("predict_action_keys") is not None:
            data.setdefault("predict_action_keys", action_params["predict_action_keys"])
        if action_params.get("obs_action_keys") is not None:
            data.setdefault("obs_action_keys", action_params["obs_action_keys"])

        epilogue_params = (processors.get("epilogue") or {}).get("params") or {}
        rtc_train = epilogue_params.get("rtc_train")
        if isinstance(rtc_train, dict):
            self.train_config.setdefault("rtc_train", dict(rtc_train))
        # Prompt/sequence layout the Dataset V2 epilogue processor applied at
        # training time. Inference must reproduce it: the padding side and
        # state binning change tokenization, and max_seq_length is the limit an
        # untruncated inference prompt must respect. Same authority argument as
        # the vision params above, so these overwrite too.
        _overwrite_from(
            data,
            epilogue_params,
            (
                "max_seq_length",
                "padding_side",
                "state_bins",
                "use_state_string_representation",
            ),
        )

        text_processor = processors.get("text") or {}
        if text_processor.get("type") is not None:
            data.setdefault("text_processor_type", text_processor["type"])
        if text_processor.get("params") is not None:
            data.setdefault("text_processor_params", dict(text_processor["params"]))

    def _load_model_config_for_wallx(self):
        model_type = self.train_config["model_type"]
        if not os.path.isdir(self._checkpoint_path):
            return
        # For Qwen models
        ckpt_config_path = os.path.join(self._checkpoint_path, "config.json")
        resolved_cfg_path = None

        if os.path.exists(ckpt_config_path):
            # Prefer checkpoint config
            resolved_cfg_path = ckpt_config_path
            logger.info(
                "[LoadModelConfig] Using checkpoint config.json: %s",
                ckpt_config_path,
            )
        else:
            # Fallback to original config path
            fallback_cfg = self.train_config.get("qwen_vl_act_config_path", None)
            if fallback_cfg is not None:
                resolved_cfg_path = fallback_cfg
                logger.info(
                    "[LoadModelConfig] Using fallback act config: %s",
                    fallback_cfg,
                )

        if resolved_cfg_path is None or (not os.path.exists(resolved_cfg_path)):
            raise ValueError(
                f"[LoadModelConfig] Cannot load model config! "
                f"Checked:\n"
                f" - Checkpoint config.json: {ckpt_config_path}\n"
                f" - Fallback path: {self.train_config.get('qwen_vl_act_config_path', None)}"
            )

        # Save back to config for consistency
        self.train_config["qwen_vl_act_config_path"] = resolved_cfg_path

        from wall_x.trainer.adapters import resolve_adapter_for_model

        adapter_cls = resolve_adapter_for_model(model_type)
        ConfigClass = adapter_cls.config_class()

        logger.info(
            "[LoadModelConfig] Loading model config from: %s", resolved_cfg_path
        )
        if resolved_cfg_path.endswith(".json"):
            self.model_config = ConfigClass.from_json_file(resolved_cfg_path)
        else:
            self.model_config = ConfigClass.from_pretrained(resolved_cfg_path)

        self.model_config.update_model_config(self.train_config)

        self.model_config._attn_implementation = "sdpa"
        self.model_config.vision_config._attn_implementation = "flash_attention_2"

        logger.info("[LoadModelConfig] Model config loaded and updated successfully.")

    def _load_data_config(self):
        # Typed path first: load_x2r_data_config builds the backend data
        # config from self.cfg (x2robot_v1); it intentionally returns None
        # for backends without one (lerobot / x2robot_v2), in which case the
        # lightweight serving-side configs below are used.
        from wall_x.trainer.adapters.base_adapter import load_x2r_data_config

        typed_dcfg = load_x2r_data_config(self.cfg)
        if typed_dcfg is not None:
            self.data_config = typed_dcfg
            return

        if self.model_type != "vga":
            self.data_config = self._build_inference_data_config()
        else:
            from wall_x.model.vga.openloop_visualization import get_data_configs

            dataload_config = get_data_configs(self.train_config.get("data", {}))
            dataload_config["predict_action_keys"] = list(
                self.cfg.task.dof_config.keys()
            )
            self.data_config = dataload_config

        self._ensure_predict_action_keys()

    def _ensure_predict_action_keys(self) -> None:
        dof_keys = list((self.train_config.get("dof_config") or {}).keys())
        obs_keys = list((self.train_config.get("agent_pos_config") or {}).keys())
        if isinstance(self.data_config, InferenceDataConfig):
            if not self.data_config.predict_action_keys:
                self.data_config.predict_action_keys = dof_keys
            if not self.data_config.obs_action_keys:
                self.data_config.obs_action_keys = obs_keys
        elif isinstance(self.data_config, dict):
            self.data_config.setdefault("predict_action_keys", dof_keys)
            self.data_config.setdefault("obs_action_keys", obs_keys)

    def _build_inference_data_config(self) -> InferenceDataConfig:
        data = self.train_config.get("data", {}) or {}

        def get(key: str, default: Any) -> Any:
            return data.get(key, self.train_config.get(key, default))

        resolution = get("resolution", {}) or {}
        dof_config = self.train_config.get("dof_config") or {}
        agent_pos_config = self.train_config.get("agent_pos_config") or {}
        return InferenceDataConfig(
            resolution=dict(resolution),
            model_type=get(
                "model_type", self.train_config.get("model_type", "qwen2_5")
            ),
            max_pixels=get("max_pixels", MAX_PIXELS),
            min_pixels=get("min_pixels", MIN_PIXELS),
            image_factor=get("image_factor", IMAGE_FACTOR),
            use_relative_action=get("use_relative_action", False),
            predict_action_keys=list(dof_config.keys()),
            obs_action_keys=list(agent_pos_config.keys()),
            max_seq_length=get("max_seq_length", None),
            padding_side=get("padding_side", "left"),
            state_bins=get("state_bins", 256),
            use_state_string_representation=get(
                "use_state_string_representation",
                self.train_config.get("use_state_string_representation", False),
            ),
            text_processor_type=get("text_processor_type", ""),
            text_processor_params=dict(get("text_processor_params", {}) or {}),
        )

if __name__ == "__main__":
    config = InferConfig()
    logger.info("%s", config.train_config)

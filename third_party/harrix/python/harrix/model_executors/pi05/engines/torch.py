"""Torch PI0.5 ModelExecutor and checkpoint-aligned model ABI pipeline.

The implementation keeps the three transformations required for numerical
consistency with v2-trained checkpoints:

1. **Model spec**: consume the shared ``Pi05ModelSpec`` resolved from the
   dataset-v2 yaml and q99 stats used by training.

2. **Image / state preprocessing**: use the shared
   ``Pi05InputPreprocessor`` for camera ordering, resize,
   normalization, state padding and PI0.5 state-string tokenization.

3. **Action post-processing**: model predicts delta-from-current-state for
   ``*_relative`` keys, so inference must add the current state back to
   recover absolute joint angles before sending to the robot. (Step 2b.)

These are model/checkpoint ABI concerns and intentionally remain inside the
Executor rather than the ServingPolicy.
"""

from __future__ import annotations

import dataclasses
import logging
import os
import time
from typing import Dict

import numpy as np
import torch
import yaml

from harrix.model_executors.config import InferConfig
from harrix.model_executors.pi05.preprocessing import (
    Pi05InputPreprocessor,
    Pi05ModelSpec,
    Pi05PreparedSample,
)
from harrix.model_executors.pi05.executor import (
    Pi05OutputPostprocessor,
    Pi05ActionLayout,
    Pi05Executor,
    resolve_output_horizon,
)
from harrix.model_executors.rtc import (
    prepare_minmax_action_prefix_batch,
)
from harrix.utils.infer_logger import InferLogger
from harrix.model_executors.pi05.contract import Pi05Engine

logger = logging.getLogger(__name__)

_DEFAULT_LEFT_EE_HOLD = (
    "0.177400,0.071765,-0.103006,0.028618,0.282764,-1.141260,0.000000"
)


# convert_wallx_to_observation mode for the v2 serving path. MUST be "train":
# the dataset-v2 pi0 epilogue already emits BCHW float images in [-1, 1] and
# pre-tokenized input_ids, so the converter must PASS IMAGES THROUGH. mode!="train"
# re-runs process_image()'s unconditional ``*2 - 1`` on the already-[-1,1] image,
# double-normalizing it to [-3, 1] and corrupting the SigLIP vision input — a
# train/deploy mismatch. The open-loop eval uses "train" for the same
# reason. ``mode`` only gates image handling in convert_wallx_to_observation
# (state/tokens are gated on obs contents), so this is safe. See the serving
# documentation.
PI0_V2_CONVERT_MODE = "train"


@dataclasses.dataclass
class _TorchPreparedBatch:
    observation: object
    proprio: torch.Tensor
    batch_size: int
    rtc_prefix: torch.Tensor | None = None
    rtc_delay: torch.Tensor | None = None
    rtc_num_steps: int | None = None


@dataclasses.dataclass(frozen=True)
class _TorchV2TaskConfig:
    dataset_config_path: str
    dof_config: dict[str, int]
    agent_pos_config: dict[str, int]


def _load_torch_v2_task_config(config) -> _TorchV2TaskConfig:
    """Resolve Torch task semantics from the dataset_v2 training ABI."""

    typed_cfg = config.typed_cfg
    dataset_config_path = typed_cfg.data.dataset_config_path
    if not os.path.isfile(dataset_config_path):
        raise FileNotFoundError(
            f"v2 dataset yaml not found at {dataset_config_path}; cannot build "
            "v2 MinMaxNormalizer for inference."
        )

    with open(dataset_config_path) as file:
        dataset_config = yaml.safe_load(file) or {}
    dataset = dataset_config.get("dataset", {})
    action_params = dataset.get("processors", {}).get("action", {}).get("params", {})
    predict_action_keys = tuple(action_params.get("predict_action_keys", []))
    obs_action_keys = tuple(action_params.get("obs_action_keys", []))
    if not predict_action_keys:
        raise ValueError(
            "v2 yaml has no dataset.processors.action.params.predict_action_keys"
        )

    task_dof = typed_cfg.task.dof_config or {}
    task_proprio = typed_cfg.task.agent_pos_config or {}
    return _TorchV2TaskConfig(
        dataset_config_path=os.path.abspath(dataset_config_path),
        dof_config={key: task_dof[key] for key in predict_action_keys},
        agent_pos_config={key: task_proprio[key] for key in obs_action_keys},
    )


class TorchPi05Engine(Pi05Engine):
    """Load and execute PI0.5 through its Torch model ABI."""

    implementation = "torch"

    def __init__(
        self,
        config,
        model_spec: Pi05ModelSpec,
        action_chunk_size: int,
    ):
        self.config = config
        self.model_spec = model_spec
        self.action_chunk_size = action_chunk_size
        self._action_width = sum(model_spec.dof_config.values())
        self.logger = InferLogger.get_model_logger("TorchPi05Engine")
        self._pi0_postprocess_cfg = dict(model_spec.pi0_postprocess)
        self._load_processor()
        self._load_model()
        self.load_ckpt()

    def _load_processor(self) -> None:
        from transformers import AutoProcessor

        processor_path = self.config.train_config["processor_path"]
        self.processor = AutoProcessor.from_pretrained(processor_path, use_fast=True)
        self.processor.tokenizer.padding_side = "left"
        self.logger.info("PI0 processor loaded from: %s", processor_path)

        if getattr(self.config.model_config, "pi05", False):
            tok_path = self._pi0_postprocess_cfg.get("paligemma_tokenizer_path")
            if not tok_path or not os.path.isfile(tok_path):
                raise FileNotFoundError(
                    "v2 yaml dataset.pi0_postprocess.paligemma_tokenizer_path "
                    f"missing or unreadable: {tok_path!r}"
                )
            import sentencepiece

            self.paligemma_tokenizer = sentencepiece.SentencePieceProcessor(
                model_file=tok_path
            )
            self.logger.info(
                "PaliGemma SentencePiece tokenizer loaded from: %s",
                tok_path,
            )
        else:
            self.paligemma_tokenizer = None

    def _load_model(self) -> None:
        from wall_x.model.pi0.pi0_pytorch import PI0Pytorch

        self.model = PI0Pytorch(self.config.model_config)

    def load_ckpt(self, checkpoint_path: str | None = None) -> None:
        """Load model weights and warm the compiled sampling path."""

        checkpoint_path = checkpoint_path or self.config.checkpoint_path
        global_step_path = os.path.join(checkpoint_path, "global_step.pth")
        if os.path.exists(global_step_path):
            global_step = torch.load(global_step_path)["global_step"]
            self.logger.info("读取ckpt的训练步数为: %s", global_step)

        fsdp_ckpt = os.path.join(checkpoint_path, "pytorch_model_fsdp.bin")
        safetensor_ckpt = os.path.join(checkpoint_path, "model.safetensors")
        if os.path.exists(fsdp_ckpt):
            state_dict = torch.load(fsdp_ckpt, map_location="cpu")
            if isinstance(state_dict, dict) and "state_dict" in state_dict:
                state_dict = state_dict["state_dict"]
        elif os.path.exists(safetensor_ckpt):
            from safetensors.torch import load_file as safe_load_file

            state_dict = safe_load_file(safetensor_ckpt, device="cpu")
        else:
            raise FileNotFoundError(
                f"No checkpoint found under {checkpoint_path}; expected "
                "pytorch_model_fsdp.bin or model.safetensors"
            )

        filtered_state_dict = {
            key[6:] if key.startswith("model.") else key: value
            for key, value in state_dict.items()
        }
        missing_keys, unexpected_keys = self.model.load_state_dict(
            filtered_state_dict,
            strict=False,
        )
        if missing_keys:
            self.logger.info("Missing checkpoint keys: %d", len(missing_keys))
        if unexpected_keys:
            self.logger.info("Unexpected checkpoint keys: %d", len(unexpected_keys))

        merged = self._merge_split_projections_into_fused(filtered_state_dict)
        if merged:
            self.logger.info("Merged %d fused projection tensor(s)", merged)

        self.model.eval()
        self.model.to(self.config.model_device)
        try:
            self._warmup_compile()
        except Exception as error:  # noqa: BLE001
            self.logger.warning(
                "_warmup_compile failed (%s: %s); "
                "first real request will pay the full compile cost.",
                type(error).__name__,
                error,
            )

    def _merge_split_projections_into_fused(self, checkpoint_state_dict) -> int:
        fused_layouts = {
            "qkv_proj": ("self_attn", ["q_proj", "k_proj", "v_proj"]),
            "gate_up_proj": ("mlp", ["gate_proj", "up_proj"]),
        }
        current_state = self.model.state_dict()
        updates = {}
        for key in current_state:
            for fused, (parent, parts) in fused_layouts.items():
                for param in ("weight", "bias"):
                    suffix = f".{parent}.{fused}.{param}"
                    if not key.endswith(suffix):
                        continue
                    base = key[: -len(f".{fused}.{param}")]
                    names = [f"{base}.{part}.{param}" for part in parts]
                    if all(name in checkpoint_state_dict for name in names):
                        updates[key] = torch.cat(
                            [checkpoint_state_dict[name] for name in names],
                            dim=0,
                        )
        if updates:
            current_state.update(updates)
            self.model.load_state_dict(current_state, strict=False)
        return len(updates)

    def _warmup_compile(self, num_warmup: int = 3) -> None:
        """Run dummy sample_actions to amortize torch.compile/autotune cost."""

        from wall_x.model.pi0.data_converter import Observation

        device = self.config.model_device
        model_config = self.config.model_config
        dtype = (
            getattr(torch, model_config.dtype)
            if isinstance(model_config.dtype, str)
            else model_config.dtype
        )
        action_dim = model_config.max_action_dim
        max_token_len = getattr(model_config, "max_token_len", 200)
        image_size = 224

        def _make_dummy_obs(batch_size: int = 1) -> Observation:
            return Observation(
                images={
                    "base_0_rgb": torch.zeros(
                        batch_size,
                        3,
                        image_size,
                        image_size,
                        dtype=torch.float32,
                        device=device,
                    ),
                    "left_wrist_0_rgb": torch.zeros(
                        batch_size,
                        3,
                        image_size,
                        image_size,
                        dtype=torch.float32,
                        device=device,
                    ),
                    "right_wrist_0_rgb": torch.zeros(
                        batch_size,
                        3,
                        image_size,
                        image_size,
                        dtype=torch.float32,
                        device=device,
                    ),
                },
                image_masks={
                    "base_0_rgb": torch.ones(
                        batch_size,
                        dtype=torch.bool,
                        device=device,
                    ),
                    "left_wrist_0_rgb": torch.ones(
                        batch_size,
                        dtype=torch.bool,
                        device=device,
                    ),
                    "right_wrist_0_rgb": torch.ones(
                        batch_size,
                        dtype=torch.bool,
                        device=device,
                    ),
                },
                state=torch.zeros(
                    batch_size,
                    action_dim,
                    dtype=torch.float32,
                    device=device,
                ),
                tokenized_prompt=torch.zeros(
                    batch_size,
                    max_token_len,
                    dtype=torch.int64,
                    device=device,
                ),
                tokenized_prompt_mask=torch.ones(
                    batch_size,
                    max_token_len,
                    dtype=torch.bool,
                    device=device,
                ),
            )

        raw_batch_sizes = os.environ.get("PI0_WARMUP_BATCH_SIZES", "1")
        batch_sizes = []
        for part in raw_batch_sizes.split(","):
            part = part.strip()
            if not part:
                continue
            try:
                batch_size = int(part)
            except ValueError:
                self.logger.warning(
                    "Ignoring invalid PI0_WARMUP_BATCH_SIZES entry: %r",
                    part,
                )
                continue
            if batch_size > 0 and batch_size not in batch_sizes:
                batch_sizes.append(batch_size)
        if not batch_sizes:
            batch_sizes = [1]

        self.logger.info(
            "_warmup_compile: warming batch_sizes=%s with %d dummy "
            "sample_actions calls each (may take 30-180s on first call for "
            "torch.compile + max-autotune)...",
            batch_sizes,
            num_warmup,
        )
        started_at = time.time()
        with torch.no_grad():
            with torch.autocast(device_type="cuda", dtype=dtype):
                for batch_size in batch_sizes:
                    observation = _make_dummy_obs(batch_size)
                    for index in range(num_warmup):
                        call_started_at = time.time()
                        self.model.sample_actions(
                            device=device,
                            observation=observation,
                            noise=None,
                            num_steps=model_config.num_steps,
                        )
                        torch.cuda.synchronize()
                        self.logger.info(
                            "  warmup B=%d call %d/%d: %.1fs",
                            batch_size,
                            index + 1,
                            num_warmup,
                            time.time() - call_started_at,
                        )
        self.logger.info(
            "_warmup_compile done in %.1fs",
            time.time() - started_at,
        )

    def sample(
        self,
        observation,
        *,
        noise=None,
        action_prefix=None,
        delay=None,
        num_steps=None,
    ):
        model_config = self.config.model_config
        dtype = (
            getattr(torch, model_config.dtype)
            if isinstance(model_config.dtype, str)
            else model_config.dtype
        )
        with torch.no_grad():
            with torch.autocast(device_type="cuda", dtype=dtype):
                return self.model.sample_actions(
                    device=self.config.model_device,
                    observation=observation,
                    noise=noise,
                    num_steps=num_steps or model_config.num_steps,
                    action_prefix=action_prefix,
                    delay=delay,
                )

    def extract_and_sample(self, observation):
        """Run the prefix and return model features plus reference actions."""

        model_config = self.config.model_config
        dtype = (
            getattr(torch, model_config.dtype)
            if isinstance(model_config.dtype, str)
            else model_config.dtype
        )
        with torch.no_grad():
            with torch.autocast(device_type="cuda", dtype=dtype):
                return self.model.extract_and_sample(
                    observation,
                    num_denoise_steps=model_config.num_steps,
                )

    # ------------------------------------------------------------------
    #                          inference path
    # ------------------------------------------------------------------

    @staticmethod
    def _move_batch_to_device(batch: Dict, device: str) -> Dict:
        return {
            key: value.to(device) if torch.is_tensor(value) else value
            for key, value in batch.items()
        }

    def _pack_batch(
        self,
        samples: list[Pi05PreparedSample],
    ) -> _TorchPreparedBatch:
        """Pack engine-neutral samples into Torch model observations."""

        from wall_x.model.pi0.data_converter import convert_wallx_to_observation

        if not samples:
            raise ValueError("PI0.5 Torch prepare_batch requires at least one request")

        camera_keys = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
        pixel_values = np.stack(
            [
                np.stack([sample.images[key] for key in camera_keys], axis=0)
                for sample in samples
            ],
            axis=0,
        )
        pixel_values = torch.from_numpy(pixel_values).permute(0, 1, 4, 2, 3)
        proprio = torch.from_numpy(
            np.stack([sample.normalized_state for sample in samples], axis=0)
        ).unsqueeze(1)
        batch = {
            "pixel_values": pixel_values,
            "proprioception": proprio,
            "input_ids": torch.from_numpy(
                np.stack([sample.token_ids for sample in samples], axis=0)
            ),
            "attention_mask": torch.from_numpy(
                np.stack([sample.token_mask for sample in samples], axis=0)
            ),
        }
        batch = self._move_batch_to_device(batch, self.config.model_device)
        converted = convert_wallx_to_observation(
            batch,
            self.processor,
            self.config.model_config,
            device=self.config.model_device,
            mode=PI0_V2_CONVERT_MODE,
            paligemma_tokenizer=self.paligemma_tokenizer,
        )
        rtc_prefix = None
        rtc_delay = None
        rtc_num_steps = None
        rtc_batch = samples.rtc_batch
        if rtc_batch is not None:
            prepared_rtc = prepare_minmax_action_prefix_batch(
                rtc_batch,
                action_min=self.model_spec.action_min,
                action_delta=self.model_spec.action_delta,
                action_horizon=self.model_spec.action_horizon,
                model_action_dim=self.config.model_config.max_action_dim,
            )
            rtc_prefix = torch.from_numpy(
                np.stack([item.actions for item in prepared_rtc])
            ).to(self.config.model_device)
            rtc_delay = torch.as_tensor(
                [item.inference_delay for item in prepared_rtc],
                device=self.config.model_device,
            )
            rtc_num_steps = rtc_batch.num_steps

        return _TorchPreparedBatch(
            observation=converted,
            proprio=batch["proprioception"],
            batch_size=len(samples),
            rtc_prefix=rtc_prefix,
            rtc_delay=rtc_delay,
            rtc_num_steps=rtc_num_steps,
        )

    def infer_batch(
        self,
        samples: list[Pi05PreparedSample],
        *,
        noise=None,
    ) -> list[np.ndarray]:
        """Pack and execute one PI0.5 batch through Torch."""

        prepared = self._pack_batch(samples)
        action_pred = self.sample(
            prepared.observation,
            noise=noise,
            action_prefix=prepared.rtc_prefix,
            delay=prepared.rtc_delay,
            num_steps=prepared.rtc_num_steps,
        )
        action_pred = action_pred[:, :, : self._action_width].float().cpu().numpy()
        return list(action_pred)

    def extract_base_features(self, observation):
        """Return engine-native PI0 prefix features and reference actions."""

        return self.extract_and_sample(observation)

    def extract_rlt_features(self, samples, *, proprio_dim, device=None):
        """Return the common Torch feature contract consumed by RLT stages."""

        prepared = self._pack_batch(samples)
        output = self.extract_base_features(prepared.observation)
        target = device or prepared.proprio.device
        return (
            output["z_images"].to(target),
            output["ref_actions"].to(target),
            prepared.proprio[:, 0, :proprio_dim].to(target),
        )

    def reset(self):
        pass

    @property
    def metadata(self):
        model_config = self.config.model_config
        return {
            "engine": self.implementation,
            "action_dim": self.config.action_dim,
            "action_horizon": self.config.action_horizon,
            "action_chunk_size": self.action_chunk_size,
            "num_inference_steps": model_config.num_steps,
            "norm_key": self.config.norm_key,
            "checkpoint_path": self.config.checkpoint_path,
            "capabilities": {"rtc": True},
        }


def _build_pi0_config(config_cls, config_kwargs):
    """Project the checkpoint config onto the active Wall-X model ABI."""

    supported = {field.name for field in dataclasses.fields(config_cls)}
    unsupported = sorted(
        name
        for name, value in config_kwargs.items()
        if name not in supported and value not in (None, False, "", [], {})
    )
    if unsupported:
        logger.warning(
            "%s does not support active config field(s): %s",
            config_cls.__name__,
            ", ".join(unsupported),
        )
    return config_cls(
        **{name: value for name, value in config_kwargs.items() if name in supported}
    )


class PI0InferConfig(InferConfig):
    """Load the trainer-owned PI0.5 checkpoint and model ABI configuration."""

    def _load_all_configs(self, train_config_path=None):
        from wall_x.config.loader import load_config
        from wall_x.model.pi0.pi0_config import PI0Config

        cfg_path = train_config_path or os.path.join(
            self._checkpoint_path,
            "config.yml",
        )
        if not os.path.isfile(cfg_path):
            raise FileNotFoundError(
                f"No config.yml at {cfg_path}; cannot load PI0 inference config."
            )

        self.typed_cfg = load_config(cfg_path)
        self.cfg = self.typed_cfg

        dataset_config_path = self.typed_cfg.data.dataset_config_path
        if dataset_config_path and not os.path.isabs(dataset_config_path):
            import wall_x

            wallx_root = os.path.abspath(
                os.path.join(os.path.dirname(wall_x.__file__), "..")
            )
            resolved = os.path.normpath(os.path.join(wallx_root, dataset_config_path))
            if not os.path.isfile(resolved):
                raise FileNotFoundError(
                    f"Cannot resolve dataset_config_path={dataset_config_path!r} "
                    f"relative to {wallx_root!r}"
                )
            self.typed_cfg.data.dataset_config_path = resolved

        model_cfg = self.typed_cfg.model
        task_cfg = self.typed_cfg.task
        raw_model = (self.typed_cfg._raw_yaml or {}).get("model", {})
        # One name for the switch across families: enable_cuda_graph, read
        # from this deployment's config. The checkpoint's own use_cuda_graph
        # answers when the deployment has no opinion, and use_cuda_graph stays
        # the spelling at the wall_x boundary below -- that is their ABI, not
        # ours.
        # The environment override is gone: a switch that can silently
        # disagree with the config is how a deployment ends up running
        # something nobody configured.
        enable_cuda_graph = getattr(self, "enable_cuda_graph", None)
        if enable_cuda_graph is None:
            checkpoint_value = getattr(model_cfg, "use_cuda_graph", None)
            if checkpoint_value is None:
                checkpoint_value = raw_model.get("use_cuda_graph", False)
            enable_cuda_graph = checkpoint_value
        use_cuda_graph = bool(enable_cuda_graph)

        def _fuse_flag(name, default=False):
            env_value = os.environ.get(f"PI0_FUSE_{name.upper()}")
            if env_value is not None:
                return env_value.strip().lower() in ("1", "true", "yes")
            return bool(raw_model.get(name, default))

        self.model_config = _build_pi0_config(
            PI0Config,
            {
                "dtype": model_cfg.dtype,
                "paligemma_variant": model_cfg.paligemma_variant,
                "action_expert_variant": model_cfg.action_expert_variant,
                "pi05": model_cfg.pi05,
                "use_state_string_representation": (
                    task_cfg.use_state_string_representation or model_cfg.pi05
                ),
                "action_dim": self.typed_cfg.action_dim,
                "action_horizon": task_cfg.action_horizon,
                "max_token_len": model_cfg.max_token_len,
                "max_state_dim": model_cfg.max_state_dim,
                "max_action_dim": model_cfg.max_action_dim,
                "proj_width": model_cfg.proj_width,
                "num_steps": model_cfg.num_steps,
                "dof_config": task_cfg.dof_config,
                "agent_pos_config": task_cfg.agent_pos_config,
                "use_cuda_graph": use_cuda_graph,
                "attn_implementation": raw_model.get("attn_implementation"),
                "use_fused_projections": _fuse_flag("use_fused_projections"),
                "use_batched_vision_encoder": _fuse_flag("use_batched_vision_encoder"),
                "rope_backend": os.environ.get(
                    "PI0_FUSE_ROPE_BACKEND",
                    raw_model.get("rope_backend", "native"),
                ),
                "use_fused_rmsnorm": _fuse_flag("use_fused_rmsnorm"),
                "use_fused_layernorm": _fuse_flag("use_fused_layernorm"),
                "use_fused_geglu": _fuse_flag("use_fused_geglu"),
                "use_flash_decode": _fuse_flag("use_flash_decode"),
                "use_bf16_adarms_dense": _fuse_flag("use_bf16_adarms_dense"),
            },
        )

        self._action_horizon = task_cfg.action_horizon
        self._action_dim = self.typed_cfg.action_dim
        self.train_config = self.typed_cfg._raw_yaml or {}
        self.train_config.setdefault(
            "dof_config",
            dict(task_cfg.dof_config or {}),
        )
        self.train_config.setdefault(
            "agent_pos_config",
            dict(task_cfg.agent_pos_config or {}),
        )

        checkpoint_path = self._checkpoint_path
        if os.path.exists(os.path.join(checkpoint_path, "preprocessor_config.json")):
            self.train_config["processor_path"] = checkpoint_path
        else:
            self.train_config.setdefault(
                "processor_path",
                getattr(model_cfg, "processor_path", None),
            )
        self._load_data_config()


def create_executor(model_config):
    config = PI0InferConfig(
        checkpoint_path=model_config.checkpoint_path,
        train_config_path=model_config.training_config_path,
        model_device=model_config.device,
        # Same rule as cam_names: InferConfig owns the default, so an unset
        # one must not arrive as None.
        **({"norm_key": model_config.norm_key} if model_config.norm_key else {}),
        action_horizon=model_config.action_horizon,
        action_dim=model_config.action_dim,
        delta_action=model_config.delta_action,
        num_inference_timesteps=model_config.num_inference_timesteps,
        enable_cuda_graph=model_config.enable_cuda_graph,
        **(
            {"cam_names": model_config.cam_names}
            if getattr(model_config, "cam_names", None)
            else {}
        ),
    )
    if not config.model_config.pi05:
        raise ValueError("family=pi05 requires a PI0.5 checkpoint/model configuration")
    task_config = _load_torch_v2_task_config(config)
    model_spec = Pi05ModelSpec.load(
        task_config.dataset_config_path,
        norm_key=config.norm_key,
        dof_config=task_config.dof_config,
        agent_pos_config=task_config.agent_pos_config,
    )
    preprocessor = Pi05InputPreprocessor(
        model_spec,
        action_dim=config.action_dim,
        max_token_len=config.model_config.max_token_len,
        clip_normalized_state=True,
    )
    action_chunk_size = resolve_output_horizon(
        getattr(model_config, "output_horizon", None),
        model_spec.action_horizon,
    )
    engine = TorchPi05Engine(
        config,
        model_spec,
        action_chunk_size=action_chunk_size,
    )
    control_mode = Pi05ActionLayout.from_model_spec(model_spec).control_mode
    fallback_left = getattr(model_config, "left_arm_target", None)
    if control_mode == "ee" and fallback_left is None:
        fallback_left = np.asarray(
            [
                float(value)
                for value in (
                    os.environ.get("ABS_EE_LEFT_HOLD") or _DEFAULT_LEFT_EE_HOLD
                ).split(",")
            ],
            dtype=np.float32,
        )
    decoder = Pi05OutputPostprocessor(
        model_spec,
        output_horizon=engine.action_chunk_size,
        fallback_left=fallback_left,
        fallback_right=getattr(model_config, "right_arm_target", None),
        clip_gripper=False,
    )
    return Pi05Executor(
        model_spec=model_spec,
        preprocessor=preprocessor,
        postprocessor=decoder,
        engine=engine,
    )


__all__ = ["create_executor", "PI0InferConfig", "TorchPi05Engine"]

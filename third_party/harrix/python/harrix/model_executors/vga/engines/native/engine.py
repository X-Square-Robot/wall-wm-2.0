"""The harrix-owned VGA execution track."""

import numpy as np
import torch

from harrix.model_executors.vga.config import action_horizon_for_frames
from harrix.model_executors.vga.engines.native.artifacts import build_model_artifacts
from harrix.model_executors.vga.contract import VGAEngine, VGAEngineOutput
from harrix.utils.infer_logger import InferLogger

#: The options VGAModelStack takes from the checkpoint's model section. This
#: is a fact about this stack's constructor, so it belongs beside the code
#: that calls it -- it used to live in the family's config module, which meant
#: the spec pre-filtered against it and then this engine filtered again.
VGA_MODEL_STACK_PARAMS = (
    "enable_action",
    "separate_flow_matching",
    "action_timestep_mapping",
    "use_sightcone_matching",
    "cross_view_masking_prob",
    "share_state_action_encoder",
    "local_alignment_pe",
    "state_attn",
    "view_as_tokens",
    "action_pred_type",
    "action_as_condition",
    "action_tokenizer_ckpt_path",
    "view_attn_block_interval",
    "action_transformer_dim",
)


def _validate_normalized_actions(actions, expected_shape):
    if tuple(actions.shape) != expected_shape:
        raise RuntimeError(
            "VGA engine returned normalized actions with shape "
            f"{tuple(actions.shape)}, expected {expected_shape}"
        )
    if not torch.isfinite(actions).all():
        raise FloatingPointError("VGA engine returned NaN or Inf actions")


class NativeEngine(VGAEngine):
    """Own VGA models, device state and denoising execution."""

    implementation = "native"

    def __init__(self, model_spec):
        """Take the resolved spec and nothing else.

        Every value here arrives already decided. The engine used to receive
        the infer config too and resolve the sampling settings itself, which
        left two objects alive with overlapping fields and the fall-back rule
        written twice.
        """

        self.model_spec = model_spec
        self.logger = InferLogger.get_model_logger("VGANativeEngine")
        self.logger.info("Initializing the VGA native engine")

        self.model_options = dict(model_spec.model_options)
        self.device = torch.device(model_spec.model_device)
        self.height = model_spec.height
        self.width = model_spec.width
        self.num_views = model_spec.num_views
        self.num_frames = model_spec.num_frames
        self.skip_interval = model_spec.skip_interval
        self.action_dim = model_spec.action_dim
        self.model_artifacts = build_model_artifacts(
            self.model_options, model_root=model_spec.model_root
        )
        self.action_video_block_mapping = model_spec.action_video_block_mapping

        self.video_mode = model_spec.video_mode
        self.video_sampling_steps = model_spec.video_sampling_steps
        self.action_mode = model_spec.action_mode
        self.action_sampling_steps = model_spec.action_sampling_steps
        self.cfg_scale = model_spec.cfg_scale
        self.seed = model_spec.seed
        self.scheduler_shift = model_spec.scheduler_shift
        self.sync_action_denoising = model_spec.sync_action_denoising
        self.enable_cuda_graph = model_spec.enable_cuda_graph
        self.action_video_condition_timestep = (
            model_spec.action_video_condition_timestep
        )
        self.deployment_profile_type = model_spec.deployment_profile_type

        self._init_pipeline()
        self._validate_model_shape()
        self._load_checkpoint(model_spec.checkpoint_path)
        self.pipe.eval().to(device=self.device)

        from harrix.model_executors.vga.engines.native.sampling.denoise import (
            DenoiseLoop,
        )

        self._loop = DenoiseLoop(
            self.pipe,
            deployment=model_spec.deployment,
            enable_cuda_graph=self.enable_cuda_graph,
            log_fn=self.logger.info,
        )
        self.logger.info("VGA native engine initialized")

    def _validate_model_shape(self):
        for name, value, factor in (
            ("height", self.height, self.pipe.height_division_factor),
            ("width", self.width, self.pipe.width_division_factor),
        ):
            if value % factor:
                raise ValueError(f"{name} must be divisible by {factor}, got {value}")

    def _resolve_num_frames(self, num_frames: int | None = None) -> int:
        value = self.num_frames if num_frames is None else num_frames
        action_horizon_for_frames(value, self.skip_interval)
        if value % 4 != 1:
            raise ValueError("num_frames must satisfy num_frames % 4 == 1")
        return int(value)

    def _validate_runtime(
        self,
        num_frames: int,
        *,
        batch_size: int = 1,
        action_sampling_steps: int | None = None,
    ) -> None:
        deployment = self.model_spec.deployment
        if deployment is None:
            return
        deployment.validate_action_sampling_steps(
            self._resolve_action_sampling_steps(action_sampling_steps)
        )
        deployment.validate_runtime(
            num_frames=num_frames,
            skip_interval=self.skip_interval,
            height=self.height,
            width=self.width,
            num_views=self.num_views,
            batch_size=batch_size,
            cfg_scale=self.cfg_scale,
            sync_action_denoising=self.sync_action_denoising,
        )

    def _resolve_action_sampling_steps(self, value: int | None = None) -> int:
        value = self.action_sampling_steps if value is None else value
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError("action_sampling_steps must be a positive integer")
        deployment = self.model_spec.deployment
        if deployment is not None:
            deployment.validate_action_sampling_steps(value)
        elif value != self.action_sampling_steps:
            raise ValueError(
                "request-level action_sampling_steps requires a deployment manifest"
            )
        return value

    @property
    def metadata(self):
        deployment = self.model_spec.deployment
        loop = getattr(self, "_loop", None)
        allowed_action_steps = (
            deployment.action_sampling.allowed_steps
            if deployment is not None
            else (self.action_sampling_steps,)
        )
        return {
            "engine": self.implementation,
            "capabilities": {"video_decode": True},
            "deployment_profile": self.deployment_profile_type,
            "video_sampler": self.video_mode,
            "video_sampling_steps": self.video_sampling_steps,
            "action_sampler": self.action_mode,
            "action_sampling_steps": self.action_sampling_steps,
            "allowed_action_sampling_steps": list(allowed_action_steps),
            "cuda_graph": (
                {"enabled": False, "fixed_num_frames": 33}
                if loop is None
                else loop.cuda_graph_metadata
            ),
        }

    def _init_pipeline(self):
        """Build the VGA model stack."""
        from harrix.model_executors.vga.engines.native.model_stack import VGAModelStack

        pipe_kwargs = {
            "torch_dtype": torch.bfloat16,
            "model_configs": list(self.model_artifacts),
            "action_video_block_mapping": (
                None
                if self.action_video_block_mapping is None
                else list(self.action_video_block_mapping)
            ),
        }
        pipe_kwargs.update(
            (key, self.model_options[key])
            for key in VGA_MODEL_STACK_PARAMS
            if key in self.model_options
        )
        pipe_kwargs["action_dim"] = self.action_dim
        pipe_kwargs["skip_interval"] = self.skip_interval
        pipe_kwargs["num_views"] = self.num_views
        pipe_kwargs["scheduler_shift"] = self.scheduler_shift
        pipe_kwargs["sync_action_denoising"] = self.sync_action_denoising
        pipe_kwargs["tokenizer_path"] = self.model_spec.tokenizer_path
        pipe_kwargs["action_video_condition_timestep"] = (
            self.action_video_condition_timestep
        )
        pipe_kwargs["deployment_profile_type"] = self.deployment_profile_type

        self.pipe = VGAModelStack(**pipe_kwargs)

    def _load_checkpoint(self, checkpoint_path: str):
        """Load the required Video/Action checkpoint pair."""
        parts = [part.strip() for part in checkpoint_path.split(",")]
        deployment = self.model_spec.deployment
        if deployment is not None:
            self.pipe.load_deployment_state_dict(
                deployment.checkpoints,
                log_fn=self.logger.info,
            )
            return
        if len(parts) != 2 or not all(parts):
            raise ValueError(
                "VGA open-loop requires exactly two checkpoint paths: Video,Action"
            )
        self.pipe.load_partial_state_dict(
            parts,
            log_fn=self.logger.info,
        )
        self.logger.info("Checkpoint loading completed and memory cleaned.")
        self.logger.info(
            "Loaded video checkpoint from %s, action from %s", parts[0], parts[1]
        )

    def infer_batch(self, prepared) -> VGAEngineOutput:
        """Run one homogeneous, preprocessed VGA batch."""

        from harrix.model_executors.vga.preprocessing import VGAPreparedBatch

        if not isinstance(prepared, VGAPreparedBatch):
            raise TypeError(
                "VGA NativeEngine requires VGAPreparedBatch, got "
                f"{type(prepared).__name__}"
            )
        batch_size = len(prepared.samples)
        if batch_size < 1:
            raise ValueError("VGA NativeEngine requires at least one sample")
        num_frames = self._resolve_num_frames(prepared.num_frames)
        action_sampling_steps = self._resolve_action_sampling_steps(
            prepared.action_sampling_steps
        )
        self._validate_runtime(
            num_frames,
            batch_size=batch_size,
            action_sampling_steps=action_sampling_steps,
        )

        images_per_view = [
            torch.from_numpy(
                np.stack(
                    [sample.images[index] for sample in prepared.samples],
                    axis=0,
                )
            )
            for index in range(self.num_views)
        ]
        normalized_state = torch.from_numpy(
            np.concatenate(
                [sample.normalized_state for sample in prepared.samples],
                axis=0,
            )
        )
        view_ids = torch.tensor(
            [sample.view_ids for sample in prepared.samples],
            dtype=torch.long,
            pin_memory=True,
        )
        actions = torch.zeros(
            (
                batch_size,
                action_horizon_for_frames(num_frames, self.skip_interval),
                self.action_dim,
            ),
            dtype=torch.float32,
        )
        result = self._loop.run(
            prompt=[sample.prompt for sample in prepared.samples],
            input_image=images_per_view,
            num_frames=num_frames,
            height=self.height,
            width=self.width,
            num_views=self.num_views,
            seed=self.seed,
            tiled=True,
            cfg_scale=self.cfg_scale,
            video_mode=self.video_mode,
            video_sampling_steps=self.video_sampling_steps,
            action_mode=self.action_mode,
            action_sampling_steps=action_sampling_steps,
            actions=actions,
            agent_pos=normalized_state,
            view_ids=view_ids,
            inference_batch_size=batch_size,
            skip_video_decode=not prepared.decode_video,
        )
        videos, normalized_actions = self._unpack_result(result)
        expected_shape = (
            batch_size,
            action_horizon_for_frames(num_frames, self.skip_interval),
            self.action_dim,
        )
        _validate_normalized_actions(normalized_actions, expected_shape)
        return VGAEngineOutput(
            normalized_actions=normalized_actions,
            videos=videos,
        )

    @staticmethod
    def _unpack_result(result):
        if (
            isinstance(result, tuple)
            and len(result) == 2
            and isinstance(result[1], torch.Tensor)
        ):
            return result
        raise RuntimeError(
            "VGA backend returned no actions; the configured checkpoint must "
            "enable action prediction"
        )

    def reset(self):
        self._loop.time_cache.clear()
        self._loop.clear_cuda_graphs()


__all__ = ["NativeEngine"]

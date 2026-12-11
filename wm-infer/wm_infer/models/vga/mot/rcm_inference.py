"""rCM video planning with checkpoint-defined sampling and explicit K/V reuse."""
import hashlib
import json
import math
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import torch

from .attention import dense_video_self_attention_mask
from .inference import mot_video_denoising_step
from .inference_runtime import MotInferenceRuntime
from .rolling_context import encode_contexts


def kv_stage_mapping(video_steps, action_steps, kv_reads=None):
    """Map each action denoising step to a video denoising stage, zero-based.

    The default spreads reads evenly: six video / twenty action steps gives
    3/3/4/3/3/4. Explicit counts also support early, late or single-stage reads.
    """
    if type(video_steps) is not int or video_steps < 1:
        raise ValueError("video_steps must be a positive integer")
    if type(action_steps) is not int or action_steps < 1:
        raise ValueError("action_steps must be a positive integer")
    if kv_reads is None:
        kv_reads = tuple((i + 1) * action_steps // video_steps - i * action_steps // video_steps
                         for i in range(video_steps))
    if (not isinstance(kv_reads, (list, tuple)) or len(kv_reads) != video_steps
            or any(type(n) is not int or n < 0 for n in kv_reads)
            or sum(kv_reads) != action_steps):
        raise ValueError("kv_reads needs one nonnegative integer per video step, summing to action_steps")
    return tuple(stage for stage, count in enumerate(kv_reads) for _ in range(count))


class FP32TimeEmbedding(torch.nn.Sequential):
    def forward(self, value):
        with torch.autocast(value.device.type, enabled=False):
            return super().forward(value.float())


def sampling_angles(config):
    scale = float(config["time_scale"])
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("time_scale must be finite and positive")
    times = config.get("rf_timesteps")
    if times:
        if any(not math.isfinite(t) or not 0 < t <= scale for t in times):
            raise ValueError("RF timesteps must be finite and in (0, time_scale]")
        angles = tuple(math.atan2(t, scale - t) for t in times)
    else:
        angles = (math.atan(float(config["sigma_max"])), *config["intermediate_angles"])
    if (not angles or len(angles) != config.get("steps", len(angles))
            or not all(math.isfinite(x) for x in angles)
            or not all(a > b for a, b in zip(angles, (*angles[1:], 0.0)))):
        raise ValueError("rCM requires decreasing positive sampling angles")
    return angles


@dataclass
class PlannerHistory:
    student: object
    teacher: object = None

    def planner_inputs(self, *args):
        memory = self.student if self.teacher is None else self.teacher
        return memory.planner_inputs(*args)


@dataclass
class VideoPlan:
    latents: torch.Tensor
    caches: list
    tokens_per_frame: int
    kv_stages: tuple

    def cache_for_action_step(self, step):
        return self.caches[self.kv_stages[step]]


class RCMVideoPlanner:
    """Owns student weights and restart RNG; action history retains the teacher.

    ``kv_source='teacher'`` evaluates the teacher at each actual student input,
    including its original noise time. Neither path re-encodes a final video.
    """

    def __init__(self, student, config, *, kv_source="student", runtime=None,
                 kv_reads=None, action_steps=20):
        if kv_source not in ("student", "teacher"):
            raise ValueError("kv_source must be 'student' or 'teacher'")
        angles = sampling_angles(config)
        self.kv_stages = kv_stage_mapping(len(angles), action_steps, kv_reads)
        self.kv_reads = tuple(self.kv_stages.count(i) for i in range(len(angles)))
        self.student, self.kv_source, self.runtime = student, kv_source, runtime
        self.config = dict(config)
        self.device = next(student.parameters()).device
        theta = torch.tensor(angles, device=self.device, dtype=torch.float64)
        self.cos, self.sin = theta.cos().float(), theta.sin().float()
        self.times = theta.sin() / (theta.cos() + theta.sin()) * float(config["time_scale"])
        self.metadata = dict(kv_source=kv_source, video_steps=len(angles), action_steps=len(self.kv_stages),
                             kv_reads=list(self.kv_reads), timesteps=self.times.cpu().tolist(),
                             restart_seed_offset=99173)
        self.reset()

    def new_session(self):
        """Share immutable weights/runtime; keep each session's restart RNG separate."""
        planner = type(self)(self.student, self.config, kv_source=self.kv_source,
                             runtime=self.runtime, kv_reads=self.kv_reads,
                             action_steps=len(self.kv_stages))
        planner.metadata.update(self.metadata)
        return planner

    def validate_policy(self, policy):
        if not (policy.num_inference_steps == len(self.kv_stages) and policy.rolling_context
                and policy.history_clip and not policy.context_actions
                and policy.action_tower.uses_content_memory
                and policy.video_attention_mask_mode == "first_frame_causal"):
            raise ValueError("rCM requires rolling-vision MoT and matching action/KV step counts")
        if next(policy.dit.parameters()).device != self.device:
            raise ValueError("teacher and student must use the same device")

    def reset(self):
        self.restart_generator = None

    def encode_history(self, teacher, action_tower, **kwargs):
        if self.runtime is not None:
            self.runtime.begin_call()
        with torch.autocast(self.device.type, dtype=torch.bfloat16,
                            enabled=self.device.type == "cuda", cache_enabled=False):
            student = encode_contexts(self.student, action_tower,
                                      **{**kwargs, "runtime": self.runtime})
            teacher_memory = (encode_contexts(teacher, action_tower, **kwargs)
                              if self.kv_source == "teacher" else None)
        return PlannerHistory(student, teacher_memory)

    @torch.no_grad()
    def sample(self, teacher, *, noise, current_latent, context, position_ids,
               history, generator=None, teacher_runtime=None):
        if self.restart_generator is None:
            seed = torch.initial_seed() if generator is None else generator.initial_seed()
            self.restart_generator = torch.Generator(device=self.device).manual_seed((seed + 99173) % 2**64)
        batch, _, frames, height, width = noise.shape
        tokens_per_frame = (height // self.student.patch_size[1]) * (width // self.student.patch_size[2])
        tokens = frames * tokens_per_frame
        origin = torch.zeros(batch, device=self.device, dtype=torch.long)
        student_kv, mask = history.student.planner_inputs(origin, tokens)
        mask[..., -tokens:] = dense_video_self_attention_mask(
            num_frames=frames, tokens_per_frame=tokens_per_frame,
            video_attention_mask_mode="first_frame_causal", device=self.device)
        teacher_kv = (history.teacher.planner_inputs(origin, tokens)[0]
                      if history.teacher is not None else None)
        kwargs = dict(context=context, video_attention_mask_mode="first_frame_causal",
                      main_video_temporal_position_ids=position_ids,
                      history_video_attention_mask=mask, export_content_keys=True)
        # Match the VAE layout: randn_like in the training sampler assigns
        # the same RNG sequence differently to channels-last tensors.
        layout = (torch.channels_last_3d if current_latent.is_contiguous(memory_format=torch.channels_last_3d)
                  else torch.contiguous_format)
        x, observed = noise.float().contiguous(memory_format=layout), current_latent.float()
        caches = []
        with torch.autocast(self.device.type, dtype=torch.bfloat16,
                            enabled=self.device.type == "cuda", cache_enabled=False):
            for stage in range(len(self.times)):
                scale = self.cos[stage] + self.sin[stage]
                inputs = x / scale
                inputs[:, :, :1] = observed
                time = self.times[stage].expand(batch)
                out = mot_video_denoising_step(
                    self.student, latents=inputs, timestep=time,
                    history_video_kv_cache=student_kv, runtime=self.runtime, **kwargs)
                clean = (x - self.sin[stage] * out["video_output"].float()) / scale
                clean[:, :, :1] = observed
                if self.kv_source == "teacher":
                    out = mot_video_denoising_step(
                        teacher, latents=inputs, timestep=time,
                        history_video_kv_cache=teacher_kv, runtime=teacher_runtime, **kwargs)
                caches.append(out["video_kv_cache"])
                x = clean
                if stage + 1 < len(self.times):
                    restart = torch.empty_like(x).normal_(generator=self.restart_generator)
                    x = self.cos[stage + 1] * x + self.sin[stage + 1] * restart
                    x[:, :, :1] = observed
        return VideoPlan(x, caches, tokens_per_frame, self.kv_stages)


def load_rcm_planner(teacher, action_tower, checkpoint, *, teacher_checkpoint,
                     kv_source="student", teacher_runtime=None, kv_reads=None,
                     action_steps=20):
    """Load a completed video EMA checkpoint, retaining the teacher action tower.

    sampling.json and components.json travel with student_ema.safetensors;
    neither the training step nor the number of video steps is hardcoded.
    """
    checkpoint = Path(checkpoint)
    if checkpoint.is_dir():
        checkpoint /= "student_ema.safetensors"
    parent = checkpoint.parent
    if checkpoint.name != "student_ema.safetensors" or not (parent / "COMPLETED").is_file():
        raise ValueError("Expected a completed student EMA checkpoint")
    components = json.loads((parent / "components.json").read_text())
    config = json.loads((parent / "sampling.json").read_text())
    if config != components["sampling"]:
        raise ValueError("Checkpoint sampling metadata disagree")
    sampling_angles(config)
    kv_stage_mapping(config["steps"], action_steps, kv_reads)
    if checkpoint.stat().st_size != components["files"][checkpoint.name]:
        raise ValueError("Incomplete EMA file")
    digest = hashlib.sha256()
    with Path(teacher_checkpoint).open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
    teacher_sha256 = digest.hexdigest()
    if components["identity"]["teacher_sha256"] != teacher_sha256:
        raise ValueError("Student was distilled from a different teacher")

    from safetensors.torch import load_file

    state = load_file(str(checkpoint), device="cpu")
    if not state or not all(k.startswith("dit.") and v.dtype == torch.float32 for k, v in state.items()):
        raise ValueError("Expected FP32 video EMA parameters with dit. prefix")
    student = deepcopy(teacher).float().eval().requires_grad_(False)
    student.load_state_dict({k.removeprefix("dit."): v for k, v in state.items()}, strict=True)
    del state
    if config.get("time_embedding_fp32"):
        for name in ("time_embedding", "time_projection"):
            original = getattr(student, name)
            setattr(student, name, FP32TimeEmbedding(*original.children()).float())
    runtime = (MotInferenceRuntime(student, action_tower, **teacher_runtime.options)
               if teacher_runtime is not None else None)
    planner = RCMVideoPlanner(student, config, kv_source=kv_source, runtime=runtime,
                              kv_reads=kv_reads, action_steps=action_steps)
    planner.metadata.update(checkpoint=str(checkpoint), student_step=components["counters"]["student"],
        ema=True, teacher_sha256=teacher_sha256, parameter_dtype="torch.float32",
        compute_dtype="bf16_autocast" if planner.device.type == "cuda" else "fp32",
        time_embedding_fp32=bool(config.get("time_embedding_fp32")),
        sampling_file=str(parent / "sampling.json"))
    return planner

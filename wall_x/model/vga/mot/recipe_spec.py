"""Compact MoT recipe specs and their expansion into the flat config contract.

A spec names the experiment variables only -- geometry, the history mechanism,
its corruption, the data template and a few training knobs -- and this module
expands it into (1) the flat ``model.mot_*`` fields ``VGAModelConfig`` carries
(the checkpoint contract, unchanged), (2) the dataset yml whose window /
action / epilogue geometry must agree with the model, and (3) the training
job json. Derived quantities are never spelled out twice:

* ``mot_action_horizon = chunk_size * chunks_per_window``
* ``mot_history_stride = chunk_size`` -- serving observes once per chunk
  boundary, so any other stride is unobservable at inference
* ``mot_video_rope_stride = vae_temporal_factor * video_stride`` -- one RoPE
  unit per window latent, the same unit the history frames use (``"auto"``);
  an explicit integer reproduces legacy recipes
* ``future_length = action_horizon // video_stride``, ``future_interval =
  video_stride``, ``history_interval = history_stride``

``history.type`` selects the whole history mechanism (the flag combination
``mot_mode.py`` otherwise only rejects after the fact):

* ``none``          -- no history
* ``video_prefix``  -- detached video-history K/V prefix (raw frames)
* ``clean_obs``     -- prefix + clean observation context, chunk-causal
* ``joint``         -- joint observation/action memory (``mot_joint_history_
  chunks``), chunk-causal, undetached
* ``rolling``       -- rolling past context (``mot/rolling_context.py``): the
  planner and every action chunk read the clip of the last window's worth of
  chunks ending at their own step -- one construction, two strides. Two knobs,
  nothing else: ``history.actions`` (interleave the context's action chunks;
  default false = vision-only, no action history anywhere) and
  ``history.dropout`` (training: probability that a chunk's action context is
  encoded as a fresh episode start). The clip is implied, so ``history.clip``
  and ``geometry.history_frames`` / ``joint_history_chunks`` stay unset.

``history.corruption`` groups the robust-copy knobs (chunk dropout, on-policy
substitution, Gaussian noise); any non-zero knob turns the robust copy on.

``objective`` (optional) holds the action flow-matching objective knobs that are
not geometry: ``action_train_shift`` (``model.mot_action_train_shift``: the
profile's 5.0 draws half of the action training noise levels above sigma 0.83,
1.0 draws them uniformly), ``video_inference_shift`` / ``action_inference_shift``
(``model.mot_video_inference_shift`` / ``model.mot_action_inference_shift``, the
shifts serving builds its denoising grids from; unset = that tower's train shift;
they need not be equal) and ``action_loss_weights: {pose | position + rotation,
gripper}``, expanded
to ``model.mot_action_loss_dim_weights`` over the dual-arm 20-D EE layout
(position 3 + rotation 6 + gripper 1 per arm).

``proprio`` (optional) turns on chunk-start proprioception through the additive
route (``model.mot_proprio_route: token_add``, the one the chunk-causal
joint-history tower accepts): ``dim`` (20 for the dual-arm EE state, the
FOLLOWER observation each chunk starts from), ``dropout`` (per noisy chunk,
training only) and ``drop_domains`` (episode types whose rows carry no proprio
at all, written to the data yml as ``chunk_relative_targets.proprio_drop_domains``
-- the handheld UMI domains in a multi-domain recipe).
"""

from __future__ import annotations

import copy
import json
import os
from types import SimpleNamespace
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

from wall_x.model.vga.mot_mode import WAN_VAE_TEMPORAL_FACTOR, derived_mot_relations

import yaml


HISTORY_TYPES = ("none", "video_prefix", "clean_obs", "joint", "rolling")

#: Values every ``chunk_ar_v2`` recipe shares; a spec never repeats them.
PROFILES: Dict[str, Dict[str, Any]] = {
    "chunk_ar_v2": {
        "mot_enabled": True,
        "mot_action_hidden_dim": 1024,
        "mot_action_ffn_dim": 4096,
        "mot_dit_init_action_tower": True,
        "mot_zero_init_action_head": True,
        "mot_video_attention_mask_mode": "first_frame_causal",
        "mot_event_zero_rope": True,
        "mot_action_train_timestep_mode": "per_chunk",
        "mot_synchronous_denoising": True,
        "mot_video_train_shift": 5.0,
        "mot_action_train_shift": 5.0,
        "mot_action_loss_noise_candidates": 10,
        "mot_proprio_dim": None,
        "mot_proprio_arm_tokens": False,
        "mot_action_target_space": "chunk_relative",
        "mot_action_cross_attn": False,
        "mot_action_rope": "own",
    }
}

PROPRIO_KEYS = ("dim", "dropout", "drop_domains")
#: ``data:`` keys. ``translation_companding`` / ``max_delta_m`` are the
#: shared-scale contract (see ``make_shared_scale_stats.py``): the stats asset
#: is derived for ONE companding, so the recipe must name the same one -- the
#: data layer refuses a file whose provenance disagrees, and the checkpoint
#: records it so serving expands the delta back.
DATA_KEYS = (
    "template",
    "stats",
    "proprio_stats",
    "translation_companding",
    "translation_step_scale",
    "max_delta_m",
)
OBJECTIVE_KEYS = (
    "action_train_shift",
    "video_inference_shift",
    "action_inference_shift",
    "action_loss_weights",
)
#: Dual-arm EE layout the MoT action head predicts: pos(3) + rot6d(6) + gripper(1) per arm.
EE20_POSITION_DIMS = (0, 1, 2, 10, 11, 12)
EE20_ROTATION_DIMS = (3, 4, 5, 6, 7, 8, 13, 14, 15, 16, 17, 18)
EE20_GRIPPER_DIMS = (9, 19)
EE20_ACTION_DIM = 20
#: ``objective.action_loss_weights`` keys. ``pose`` is the shorthand for
#: position + rotation together (what a per-domain q01/q99 asset wanted, where
#: the two blocks share a normalized scale); a shared-scale + companded asset
#: separates them, because companding changes the position block's normalized
#: spread and leaves the rotation block's alone.
ACTION_LOSS_WEIGHT_KEYS = ("pose", "position", "rotation", "gripper")

CORRUPTION_KEYS = (
    "chunk_dropout",
    "onpolicy_prob",
    "onpolicy_max_sigma",
    "noise_prob",
    "noise_std",
    "exclude_dims",
    "warmup_steps",
)


@dataclass(frozen=True)
class Geometry:
    chunk_size: int
    chunks_per_window: int
    video_stride: int
    history_frames: int = 0
    joint_history_chunks: int = 0
    video_rope_stride: Any = "auto"

    def __post_init__(self):
        if (
            self.chunk_size <= 0
            or self.chunks_per_window <= 0
            or self.video_stride <= 0
        ):
            raise ValueError(
                "geometry: chunk_size, chunks_per_window, video_stride must be > 0"
            )
        if self.history_frames < 0 or self.joint_history_chunks < 0:
            raise ValueError(
                "geometry: history_frames / joint_history_chunks must be >= 0"
            )
        if self.action_horizon % self.video_stride:
            raise ValueError(
                f"geometry: action_horizon {self.action_horizon} must be a multiple of "
                f"video_stride {self.video_stride}"
            )
        if (self.action_horizon // self.video_stride) % WAN_VAE_TEMPORAL_FACTOR:
            raise ValueError(
                "geometry: the window must contain a whole number of VAE latent frames: "
                f"{self.action_horizon}/{self.video_stride} raw video frames is not a "
                f"multiple of {WAN_VAE_TEMPORAL_FACTOR}"
            )
        if self.video_rope_stride != "auto" and int(self.video_rope_stride) <= 0:
            raise ValueError(
                "geometry: video_rope_stride must be 'auto' or a positive int"
            )

    @property
    def action_horizon(self) -> int:
        return self.chunk_size * self.chunks_per_window

    @property
    def history_stride(self) -> int:
        return self.chunk_size

    @property
    def clip_raw_history_frames(self) -> int:
        """history.clip: raw frames of the previous window the data yml delivers."""
        return self.action_horizon // self.video_stride

    @property
    def clip_history_latents(self) -> int:
        """history.clip: the history latents the model attends to (the
        window's own encoding of ``1 + raw / WAN_VAE_TEMPORAL_FACTOR``)."""
        return 1 + self.action_horizon // self.steps_per_latent

    @property
    def steps_per_latent(self) -> int:
        return WAN_VAE_TEMPORAL_FACTOR * self.video_stride

    @property
    def rope_stride(self) -> int:
        if self.video_rope_stride == "auto":
            return self.steps_per_latent
        return int(self.video_rope_stride)

    @property
    def num_video_frames(self) -> int:
        return 1 + self.action_horizon // self.steps_per_latent

    @property
    def uniform_time_axis(self) -> bool:
        return self.rope_stride == self.steps_per_latent


@dataclass(frozen=True)
class History:
    type: str = "none"
    chunk_causal: Optional[bool] = None
    corruption: Dict[str, Any] = field(default_factory=dict)
    #: previous-window video clip instead of sparse still frames
    #: (``model.mot_history_clip``): frame count and stride are derived from
    #: the geometry, so ``geometry.history_frames`` must stay unset.
    clip: bool = False
    #: what the noisy window's action tokens read from the joint memory
    #: (``model.mot_action_reads``): ``memory`` or ``own_obs``.
    action_reads: str = "memory"
    #: ``type: rolling`` only -- see the module docstring.
    actions: bool = False
    dropout: float = 0.0

    def __post_init__(self):
        if self.type not in HISTORY_TYPES:
            raise ValueError(
                f"history.type must be one of {HISTORY_TYPES}, got {self.type!r}"
            )
        unknown = set(self.corruption) - set(CORRUPTION_KEYS)
        if unknown:
            raise ValueError(f"history.corruption: unknown keys {sorted(unknown)}")
        if self.corruption and self.type != "joint":
            raise ValueError("history.corruption only applies to history.type=joint")
        if self.clip and self.type == "none":
            raise ValueError("history.clip needs a history type other than none")
        if self.type == "rolling":
            # every context IS a clip; there is nothing to choose
            object.__setattr__(self, "clip", True)
            if self.chunk_causal is False:
                raise ValueError("history.type=rolling is chunk-causal by construction")
            if not 0.0 <= float(self.dropout) < 1.0:
                raise ValueError("history.dropout must be in [0, 1)")
        elif self.actions or self.dropout:
            raise ValueError("history.actions / history.dropout need history.type=rolling")
        if self.action_reads not in ("memory", "own_obs"):
            raise ValueError("history.action_reads must be memory or own_obs")
        if self.action_reads != "memory" and self.type != "joint":
            raise ValueError("history.action_reads only applies to history.type=joint")
        if self.action_reads == "own_obs" and self.corruption:
            raise ValueError(
                "history.action_reads=own_obs never reads history actions; drop "
                "history.corruption"
            )

    @property
    def effective_chunk_causal(self) -> bool:
        if self.chunk_causal is not None:
            return bool(self.chunk_causal)
        return self.type in ("clean_obs", "joint", "rolling")


@dataclass(frozen=True)
class RecipeSpec:
    name: str
    profile: str
    geometry: Geometry
    history: History
    data: Dict[str, Any]
    train: Dict[str, Any] = field(default_factory=dict)
    job: Dict[str, Any] = field(default_factory=dict)
    #: Action flow-matching objective knobs, see the module docstring.
    objective: Dict[str, Any] = field(default_factory=dict)
    #: Chunk-start proprioception (additive route), see the module docstring.
    proprio: Dict[str, Any] = field(default_factory=dict)
    #: ``model.mot_action_rope``: ``own`` (the action tower's 1D table) or
    #: ``video_lattice`` (action steps on the video tower's time axis at
    #: ``step / mot_video_rope_stride`` -- needs the uniform time axis).
    action_rope: str = "own"

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "RecipeSpec":
        raw = dict(raw)
        profile = raw.pop("profile", "chunk_ar_v2")
        if profile not in PROFILES:
            raise ValueError(f"unknown profile {profile!r}; known: {sorted(PROFILES)}")
        geometry = Geometry(**raw.pop("geometry"))
        history = History(**raw.pop("history", {}))
        if history.type == "joint" and geometry.joint_history_chunks <= 0:
            raise ValueError(
                "history.type=joint needs geometry.joint_history_chunks > 0"
            )
        if history.type != "joint" and geometry.joint_history_chunks:
            raise ValueError("geometry.joint_history_chunks needs history.type=joint")
        if history.clip and geometry.history_frames:
            raise ValueError(
                "history.clip derives the history frames from the window geometry; "
                "drop geometry.history_frames"
            )
        if history.type != "none" and not history.clip and geometry.history_frames <= 0:
            raise ValueError(
                f"history.type={history.type} needs geometry.history_frames > 0"
            )
        if history.type == "none" and geometry.history_frames:
            raise ValueError("history.type=none but geometry.history_frames > 0")
        data = raw.pop("data")
        for key in ("template", "stats"):
            if key not in data:
                raise ValueError(f"data.{key} is required")
        unknown = set(data) - set(DATA_KEYS)
        if unknown:
            raise ValueError(f"data: unknown keys {sorted(unknown)}")
        if "max_delta_m" in data and not float(data["max_delta_m"]) > 0:
            raise ValueError("data.max_delta_m must be > 0")
        action_rope = raw.pop("action_rope", "own")
        if action_rope not in ("own", "video_lattice", "content_memory"):
            raise ValueError("action_rope must be own, video_lattice or content_memory")
        if action_rope == "video_lattice" and not geometry.uniform_time_axis:
            raise ValueError(
                "action_rope=video_lattice rotates action steps on the video axis and "
                "needs geometry.video_rope_stride: auto (the uniform time axis)"
            )
        objective = raw.pop("objective", {}) or {}
        unknown = set(objective) - set(OBJECTIVE_KEYS)
        if unknown:
            raise ValueError(f"objective: unknown keys {sorted(unknown)}")
        for key in ("action_train_shift", "video_inference_shift", "action_inference_shift"):
            if key in objective and float(objective[key]) <= 0:
                raise ValueError(f"objective.{key} must be > 0")
        weights = objective.get("action_loss_weights")
        if weights is not None:
            unknown = set(weights) - set(ACTION_LOSS_WEIGHT_KEYS)
            if unknown:
                raise ValueError(
                    f"objective.action_loss_weights: unknown keys {sorted(unknown)}; "
                    f"expected {list(ACTION_LOSS_WEIGHT_KEYS)}"
                )
            if "pose" in weights and ("position" in weights or "rotation" in weights):
                raise ValueError(
                    "objective.action_loss_weights: 'pose' is the shorthand for "
                    "position + rotation; name either pose or the two blocks, not both"
                )
            if any(float(v) < 0 for v in weights.values()):
                raise ValueError("objective.action_loss_weights must be >= 0")
        proprio = raw.pop("proprio", {}) or {}
        unknown = set(proprio) - set(PROPRIO_KEYS)
        if unknown:
            raise ValueError(f"proprio: unknown keys {sorted(unknown)}")
        if proprio:
            if int(proprio.get("dim", 0)) <= 0:
                raise ValueError("proprio.dim must be a positive integer")
            if not 0.0 <= float(proprio.get("dropout", 0.0)) < 1.0:
                raise ValueError("proprio.dropout must be in [0, 1)")
            domains = proprio.get("drop_domains", [])
            if isinstance(domains, str) or not all(isinstance(d, str) and d for d in domains):
                raise ValueError("proprio.drop_domains must be a list of episode types")
        spec = cls(
            name=raw.pop("name"),
            profile=profile,
            geometry=geometry,
            history=history,
            data=data,
            train=raw.pop("train", {}) or {},
            job=raw.pop("job", {}) or {},
            objective=objective,
            proprio=proprio,
            action_rope=action_rope,
        )
        if raw:
            raise ValueError(f"unknown spec keys {sorted(raw)}")
        return spec


def load_spec(path: str) -> RecipeSpec:
    with open(path) as handle:
        return RecipeSpec.from_dict(yaml.safe_load(handle))


def history_fields(history: History, geometry: Geometry) -> Dict[str, Any]:
    """The history-mechanism flags one ``history.type`` stands for."""
    frames = geometry.clip_history_latents if history.clip else geometry.history_frames
    if history.type == "none":
        out = dict(
            mot_num_history_frames=0,
            mot_detach_history_kv=True,
            mot_clean_obs_context=False,
            mot_joint_history_chunks=0,
        )
    elif history.type == "video_prefix":
        out = dict(
            mot_num_history_frames=frames,
            mot_detach_history_kv=True,
            mot_clean_obs_context=False,
            mot_joint_history_chunks=0,
        )
    elif history.type == "clean_obs":
        out = dict(
            mot_num_history_frames=frames,
            mot_detach_history_kv=True,
            mot_clean_obs_context=True,
            mot_joint_history_chunks=0,
        )
    elif history.type == "rolling":
        out = dict(
            mot_num_history_frames=frames,
            mot_detach_history_kv=False,
            mot_clean_obs_context=False,
            mot_joint_history_chunks=0,
            mot_rolling_context=True,
            mot_context_actions=bool(history.actions),
            mot_context_dropout=float(history.dropout),
        )
    else:  # joint
        out = dict(
            mot_num_history_frames=frames,
            mot_detach_history_kv=False,
            mot_clean_obs_context=True,
            mot_joint_history_chunks=geometry.joint_history_chunks,
        )
    out["mot_action_chunk_causal"] = history.effective_chunk_causal
    out["mot_history_clip"] = bool(history.clip)
    out["mot_action_reads"] = history.action_reads
    return out


def corruption_fields(corruption: Dict[str, Any]) -> Dict[str, Any]:
    c = dict(corruption)
    out = dict(
        mot_joint_history_noise_prob=float(c.get("noise_prob", 0.0)),
        mot_joint_history_noise_std=float(c.get("noise_std", 0.0)),
        mot_joint_history_chunk_dropout=float(c.get("chunk_dropout", 0.0)),
        mot_joint_history_noise_warmup_steps=int(c.get("warmup_steps", 0)),
        mot_joint_history_noise_exclude_dims=[
            int(v) for v in c.get("exclude_dims", ())
        ],
        mot_joint_history_onpolicy_prob=float(c.get("onpolicy_prob", 0.0)),
        mot_joint_history_onpolicy_max_sigma=float(c.get("onpolicy_max_sigma", 0.5)),
    )
    active = any(
        out[k] > 0
        for k in (
            "mot_joint_history_noise_prob",
            "mot_joint_history_chunk_dropout",
            "mot_joint_history_onpolicy_prob",
        )
    )
    out["mot_joint_history_robust_copy"] = bool(active)
    return out


def model_fields(spec: RecipeSpec) -> Dict[str, Any]:
    """Every ``model.mot_*`` field the spec stands for (the flat contract)."""
    g, h = spec.geometry, spec.history
    out = dict(PROFILES[spec.profile])
    out.update(
        mot_action_chunk_size=g.chunk_size,
        mot_action_horizon=g.action_horizon,
        mot_history_stride=g.video_stride if h.clip else g.history_stride,
        mot_video_rope_stride=g.rope_stride,
    )
    out.update(history_fields(h, g))
    out.update(corruption_fields(h.corruption))
    out["mot_action_rope"] = spec.action_rope
    out.update(objective_fields(spec.objective))
    if spec.proprio:
        out["mot_proprio_dim"] = int(spec.proprio["dim"])
        out["mot_proprio_route"] = "token_add"
        out["mot_proprio_dropout"] = float(spec.proprio.get("dropout", 0.0))
    return out


def objective_fields(objective: Dict[str, Any]) -> Dict[str, Any]:
    """``objective`` -> flat model fields; absent keys keep the profile values."""
    out: Dict[str, Any] = {}
    if "action_train_shift" in objective:
        out["mot_action_train_shift"] = float(objective["action_train_shift"])
    for tower in ("video", "action"):
        if f"{tower}_inference_shift" in objective:
            out[f"mot_{tower}_inference_shift"] = float(objective[f"{tower}_inference_shift"])
    weights = objective.get("action_loss_weights")
    if weights is not None:
        pose = float(weights.get("pose", 1.0))
        position = float(weights.get("position", pose))
        rotation = float(weights.get("rotation", pose))
        gripper = float(weights.get("gripper", 1.0))
        by_dim = []
        for dim in range(EE20_ACTION_DIM):
            if dim in EE20_GRIPPER_DIMS:
                by_dim.append(gripper)
            elif dim in EE20_POSITION_DIMS:
                by_dim.append(position)
            else:
                by_dim.append(rotation)
        out["mot_action_loss_dim_weights"] = by_dim
    return out


def _set(d: Dict[str, Any], path: str, value: Any) -> None:
    keys = path.split(".")
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = value


def _get(d: Dict[str, Any], path: str, default=None):
    for k in path.split("."):
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


def expand_data_yml(spec: RecipeSpec, template: Dict[str, Any]) -> Dict[str, Any]:
    """The dataset yml: the template's sources/filters/processors with every
    geometry-bound key rewritten from the spec."""
    g, h = spec.geometry, spec.history
    out = copy.deepcopy(template)
    ds = out["dataset"]
    _set(ds, "window.action_horizon", g.action_horizon)
    raw_frames = g.clip_raw_history_frames if h.clip else g.history_frames
    raw_stride = g.video_stride if h.clip else g.history_stride
    _set(ds, "window.history_length", raw_frames)
    _set(ds, "window.history_interval", raw_stride if raw_frames else 1)
    _set(ds, "window.future_length", g.action_horizon // g.video_stride)
    _set(ds, "window.future_interval", g.video_stride)
    params = ds["processors"]["action"].setdefault("params", {})
    if h.type == "joint":
        params["history_chunks"] = g.joint_history_chunks
    elif h.type == "rolling" and h.actions:
        # the context's action chunks: one window's worth, like its clip
        params["history_chunks"] = g.chunks_per_window
    else:
        params.pop("history_chunks", None)
    targets = params.setdefault("chunk_relative_targets", {})
    targets["chunk_size"] = g.chunk_size
    targets["action_stats_path"] = spec.data["stats"]
    targets["proprio_stats_path"] = spec.data.get("proprio_stats", spec.data["stats"])
    if spec.proprio.get("drop_domains"):
        targets["proprio_drop_domains"] = list(spec.proprio["drop_domains"])
    else:
        targets.pop("proprio_drop_domains", None)
    # The shared-scale contract: the non-linear pre-transform the stats asset
    # was derived under, and the physical sanity bound applied before it.
    # Written explicitly (never inherited from the template) so a spec that
    # names a plain asset cannot pick up a companding from a stale template.
    for key, target_key in (
        ("translation_companding", "translation_companding"),
        ("translation_step_scale", "translation_step_scale"),
        ("max_delta_m", "max_delta_m"),
    ):
        if key in spec.data:
            targets[target_key] = copy.deepcopy(spec.data[key])
        else:
            targets.pop(target_key, None)
    ep = ds["processors"]["epilogue"].setdefault("params", {})
    ep["num_history_frames"] = raw_frames
    ep["history_stride"] = raw_stride
    ep["video_rope_stride"] = g.rope_stride
    if h.clip:
        # A pinned episode-first still inside the clip would corrupt it; the
        # epilogue asserts its flag equals the window strategy's.
        _set(ds, "window.params.pin_episode_first_frame", False)
        ep["prepend_episode_first_frame"] = False
    return out


def expand_train_yml(
    spec: RecipeSpec, base: Dict[str, Any], data_yml_path: str
) -> Dict[str, Any]:
    """The train yml: the base's non-MoT sections with the spec's model fields,
    data geometry, run name and save path written over it."""
    out = copy.deepcopy(base)
    model = out["model"]
    for key in [k for k in model if k.startswith("mot_")]:
        del model[key]
    model.update(model_fields(spec))
    if spec.proprio:
        # The encoder is a module of its own; zero-initialized, so if it is not
        # trainable the proprio conditioning silently stays a no-op.
        trainable = list(model.get("trainable_models") or [])
        if "mot_proprio_encoder" not in trainable:
            trainable.append("mot_proprio_encoder")
        model["trainable_models"] = trainable
    out["data"]["dataset_config_path"] = data_yml_path
    out["data"]["mot_video_stride"] = spec.geometry.video_stride
    out["data"]["mot_chunk_relative_action"] = True
    out["data"]["mot_recipe_spec"] = spec.name
    _set(out, "logging.log_name", spec.name)
    save_root = spec.train.get("save_root") or os.path.dirname(
        _get(out, "checkpoint.save_path", "")
    )
    _set(out, "checkpoint.save_path", os.path.join(save_root, f"train_{spec.name}"))
    for key, value in spec.train.items():
        if key == "save_root":
            continue
        _set(out, key, value)  # dotted overrides, e.g. hyperparams.batch_size_per_gpu
    return out


def expand_job_json(
    spec: RecipeSpec,
    base: Dict[str, Any],
    train_yml_path: str,
    base_train_yml_path: str,
) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    job = spec.job
    out["name"] = job.get("name", f"vga-mot-{spec.name.replace('_', '-')}")
    cmd = out["jobSpec"]["command"]
    if os.path.basename(base_train_yml_path) not in cmd:
        raise ValueError(
            "base job json does not launch the base train yml; cannot rewrite its command"
        )
    cmd = cmd.replace(base_train_yml_path, train_yml_path).replace(
        os.path.basename(base_train_yml_path), os.path.basename(train_yml_path)
    )
    gpus = int(job.get("gpus", 0))
    if gpus:
        import re

        cmd = re.sub(r"NPROC=\d+", f"NPROC={gpus}", cmd)
        for res in out["jobSpec"]["resources"]:
            if "gpu" in res["name"]:
                res["quantity"] = gpus
    out["jobSpec"]["command"] = cmd
    return out


def check_relations(
    model: Dict[str, Any],
    data: Dict[str, Any],
    *,
    video_stride: Optional[int] = None,
    strict: bool = True,
) -> Tuple[str, ...]:
    """Cross-check a flat ``model.mot_*`` dict against a data yml dict (and,
    when given, the train yml's ``data.mot_video_stride``). Returns the
    violated relations; raises when ``strict``."""
    problems = []
    chunk = int(model["mot_action_chunk_size"])
    horizon = int(model["mot_action_horizon"])
    stride = int(video_stride) if video_stride is not None else None
    ds = data["dataset"]
    if _get(ds, "window.action_horizon") != horizon:
        problems.append("window.action_horizon != mot_action_horizon")
    model_frames = int(model.get("mot_num_history_frames", 0))
    expected_epilogue_frames = (
        (model_frames - 1) * WAN_VAE_TEMPORAL_FACTOR
        if model.get("mot_history_clip", False)
        else model_frames
    )
    if expected_epilogue_frames != int(
        _get(ds, "processors.epilogue.params.num_history_frames", 0)
    ):
        problems.append(
            "epilogue.num_history_frames != mot_num_history_frames"
            + (
                " x 4 raw frames (history.clip)"
                if model.get("mot_history_clip")
                else ""
            )
        )
    if int(model.get("mot_num_history_frames", 0)) and _get(
        ds, "window.history_interval"
    ) != int(model["mot_history_stride"]):
        problems.append("window.history_interval != mot_history_stride")
    if _get(ds, "processors.epilogue.params.history_stride") != int(
        model["mot_history_stride"]
    ):
        problems.append("epilogue.history_stride != mot_history_stride")
    if _get(ds, "processors.epilogue.params.video_rope_stride") != int(
        model["mot_video_rope_stride"]
    ):
        problems.append("epilogue.video_rope_stride != mot_video_rope_stride")
    if _get(ds, "processors.action.params.chunk_relative_targets.chunk_size") != chunk:
        problems.append(
            "action.chunk_relative_targets.chunk_size != mot_action_chunk_size"
        )
    joint = int(model.get("mot_joint_history_chunks", 0))
    if joint and _get(ds, "processors.action.params.history_chunks") != joint:
        problems.append("action.history_chunks != mot_joint_history_chunks")
    if model.get("mot_rolling_context") and model.get("mot_context_actions"):
        context_chunks = int(model.get("mot_num_history_frames", 0)) - 1
        if _get(ds, "processors.action.params.history_chunks") != context_chunks:
            problems.append(
                "action.history_chunks != mot_num_history_frames - 1 (the rolling "
                "context's action chunks)"
            )
    for rel in derived_mot_relations(SimpleNamespace(**model), video_stride=stride):
        problems.append(f"{rel.name}: {rel.message}")
    if strict and problems:
        raise ValueError("recipe relations violated: " + "; ".join(problems))
    return tuple(problems)


def expand(
    spec: RecipeSpec,
    *,
    base_train_yml: str,
    base_job_json: Optional[str],
    out_dir: str,
    job_dir: Optional[str] = None,
) -> Dict[str, str]:
    """Expand a spec next to the base recipe; returns the written paths."""
    with open(base_train_yml) as handle:
        base = yaml.safe_load(handle)
    with open(spec.data["template"]) as handle:
        template = yaml.safe_load(handle)
    data_name = f"data_mot_{spec.name}.yml"
    train_name = f"vga_mot_{spec.name}.yml"
    data_path = os.path.join(out_dir, data_name)
    train_path = os.path.join(out_dir, train_name)
    data_yml = expand_data_yml(spec, template)
    train_yml = expand_train_yml(spec, base, data_path)
    header = f"# GENERATED by make_mot_recipe.py from spec '{spec.name}' -- edit the spec, not this file.\n"
    with open(data_path, "w") as handle:
        handle.write(header)
        yaml.safe_dump(data_yml, handle, sort_keys=False, allow_unicode=True)
    with open(train_path, "w") as handle:
        handle.write(header)
        yaml.safe_dump(train_yml, handle, sort_keys=False, allow_unicode=True)
    written = {"train_yml": train_path, "data_yml": data_path}
    if base_job_json:
        with open(base_job_json) as handle:
            job_base = json.load(handle)
        job = expand_job_json(spec, job_base, train_path, base_train_yml)
        job_path = os.path.join(
            job_dir or os.path.dirname(base_job_json), f"vga_mot_{spec.name}.json"
        )
        with open(job_path, "w") as handle:
            json.dump(job, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
        written["job_json"] = job_path
    return written


__all__ = [
    "Geometry",
    "History",
    "RecipeSpec",
    "PROFILES",
    "HISTORY_TYPES",
    "load_spec",
    "model_fields",
    "expand_data_yml",
    "expand_train_yml",
    "expand_job_json",
    "check_relations",
    "expand",
]

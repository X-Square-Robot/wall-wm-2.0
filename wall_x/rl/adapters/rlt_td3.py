"""RLTTD3Adapter — RLT TD3 algorithm 具体实例.

继承 OffPolicyAdapter；actor 条件和 BC 监督解耦：actor 始终
以 base-policy ref_action 为输入，human intervention 只替换 BC target。

Provides module specs + transition_schema + ingest_step, and
compute_critic_loss + compute_actor_loss + build_push_payload + algo_extras.
"""

from typing import Dict, Any, List, Tuple, Optional
import base64
import hashlib
import io
import json
import logging
import queue
import threading

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

from wall_x.data.backends.x2robot_v2.jax_image_preprocess import (
    JAX_V2_IMAGE_PREPROCESS_ABI,
)
from wall_x.rl.adapters.off_policy_base import (
    OffPolicyAdapter,
    ModuleSpec,
    TransitionSchema,
    FieldSpec,
    CriticStepResult,
    ActorStepResult,
)
from wall_x.rl.base_policy import make_base_policy_extractor
from wall_x.rl.models.encoder import RLTEncoderDecoder
from wall_x.rl.models.actor import RLTActor
from wall_x.rl.models.critic import RLTCritic

logger = logging.getLogger(__name__)
_REWARD_EPS = 1e-6


def compute_file_sha256(path: str) -> str:
    """Streaming sha256 of a file, or ``""`` for a falsy path.

    Shared between the TD3 trainer's encoder-hash provenance and the serving
    ``metainfo_echo`` (encoder_hash / base ckpt model_hash). Keeping a single
    implementation guarantees the digest the trainer pushes and the digest the
    server echoes are byte-identical (no drift).
    """
    if not path:
        return ""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


class RLTTD3Adapter(OffPolicyAdapter):
    """RLT TD3 off-policy adapter — first concrete RLT implementation."""

    def __init__(self, *, cfg):
        self.cfg = cfg
        # Build base-policy extractor via factory.
        # The extractor owns its own frozen base-policy model (construction +
        # weight loading + freeze + eval lifecycle). Unlike the old approach
        # where PI0Adapter was in frozen_module_specs and the trainer tracked
        # it as an nn.Module, the extractor is now fully adapter-private.
        # NOTE: TorchPi0Extractor builds the heavy base-policy model here in
        # __init__, so it runs at adapter-construction time rather than at
        # trainer _setup.  Acceptable trade-off: keeps the trainer free from
        # base-policy type awareness.
        self._extractor = make_base_policy_extractor(cfg)
        # Lazy device guard: True once _extractor has been moved to the
        # encoder's device (DDP path; real device via next(parameters())).
        self._extractor_on_device: bool = False
        self._encoder_ckpt_path = cfg.model.encoder_checkpoint_path
        # Lazy hash — only computed on first build_push_payload call.
        # Init-time hashing would require ckpt to exist on disk, which dev/test envs may not have.
        self._encoder_hash: Optional[str] = None
        self._action_chunk_dim = (
            cfg.model.actor.action_horizon * cfg.model.actor.action_dim
        )
        self._chunk_size = cfg.model.actor.rl_chunk_size
        self._action_dim = cfg.model.actor.action_dim
        self._action_horizon = cfg.model.actor.action_horizon
        self._action_output_limit = float(
            getattr(cfg.model.actor, "action_output_limit", 0.0) or 0.0
        )
        if (
            not np.isfinite(self._action_output_limit)
            or self._action_output_limit < 0.0
        ):
            raise ValueError("model.actor.action_output_limit must be finite and >= 0")
        target_action_clip = float(
            getattr(cfg.hyperparams, "target_action_clip", 0.0) or 0.0
        )
        if self._action_output_limit > 0.0 and not np.isclose(
            target_action_clip,
            self._action_output_limit,
            rtol=0.0,
            atol=1e-12,
        ):
            raise ValueError(
                "hyperparams.target_action_clip must equal "
                "model.actor.action_output_limit when bounded action support is enabled; "
                f"got {target_action_clip} vs {self._action_output_limit}"
            )
        # gamma^C: a transition spans one execute-chunk (C frames), so the Bellman
        # step is discounted by gamma**C, NOT flat gamma.
        self._gamma_c = float(self.cfg.hyperparams.gamma) ** self._chunk_size
        # Per-joint BC weights. Default unit vector = mathematically identical to plain
        # l2_sum (true no-op). Real inverse-variance weights get pasted into config after
        # dozens of warmup episodes are collected.
        jw = (
            getattr(self.cfg.hyperparams, "bc_joint_weights", None)
            or [1.0] * self._action_dim
        )
        self._bc_joint_weights = torch.tensor(jw, dtype=torch.float32)
        if self._bc_joint_weights.numel() != self._action_dim:
            raise ValueError(
                f"bc_joint_weights length {self._bc_joint_weights.numel()} "
                f"!= action_dim {self._action_dim}"
            )
        # trainer sets via set_current_step() before ingest_step / build_push_payload
        self._current_step = 0

    def _compute_encoder_hash(self, path: str) -> str:
        return compute_file_sha256(path)

    # ---- module specs ----
    def trainable_module_specs(self) -> Dict[str, ModuleSpec]:
        m = self.cfg.model
        h = self.cfg.hyperparams
        projection = m.feature_projection
        return {
            "actor": ModuleSpec(
                factory=lambda: RLTActor(
                    z_rl_dim=m.encoder.dim,
                    proprio_dim=m.actor.proprio_dim,
                    action_dim=m.actor.action_dim,
                    action_horizon=m.actor.action_horizon,
                    rl_chunk_size=m.actor.rl_chunk_size,
                    hidden_dim=m.actor.hidden_dim,
                    num_layers=m.actor.num_layers,
                    squash_output=getattr(m.actor, "squash_output", False),
                    action_output_limit=getattr(m.actor, "action_output_limit", 0.0),
                    fixed_sigma=h.fixed_sigma,
                    sigma_target=h.sigma_target,
                    noise_clip=h.noise_clip,
                    ref_dropout_min=h.ref_dropout_min,
                    ref_dropout_max=h.ref_dropout_max,
                    forward_mode=m.actor.forward_mode,
                    residual_scale=m.actor.residual_scale,
                    use_feature_projections=projection.use_feature_projections,
                    z_proj_dim=projection.z_proj_dim,
                    proprio_proj_dim=projection.proprio_proj_dim,
                    action_proj_dim=projection.action_proj_dim,
                ),
                fsdp_wrap_policy=None,
                optimizer_cfg={"name": "AdamW", "lr": h.actor_lr},
            ),
            "critic": ModuleSpec(
                factory=lambda: RLTCritic(
                    z_rl_dim=m.encoder.dim,
                    proprio_dim=m.actor.proprio_dim,
                    action_chunk_dim=self._action_chunk_dim,
                    hidden_dim=m.critic.hidden_dim,
                    num_layers=m.critic.num_layers,
                    use_feature_projections=projection.use_feature_projections,
                    z_proj_dim=projection.z_proj_dim,
                    proprio_proj_dim=projection.proprio_proj_dim,
                    action_proj_dim=projection.action_proj_dim,
                ),
                fsdp_wrap_policy=None,
                optimizer_cfg={"name": "AdamW", "lr": h.critic_lr},
            ),
        }

    def target_module_specs(self) -> Dict[str, str]:
        return {"target_actor": "actor", "target_critic": "critic"}

    def frozen_module_specs(self) -> Dict[str, ModuleSpec]:
        # The base policy is not a frozen ModuleSpec. The extractor
        # (self._extractor) owns the base-policy model privately — the trainer
        # never sees it as an nn.Module and never loads/saves it via ckpt_path.
        # Only the encoder remains as a frozen module (loaded from encoder ckpt).
        return {
            "encoder": ModuleSpec(
                # 用完整 RLTEncoderDecoder 实例; ckpt 仅含 encoder.* keys, trainer load 走 strict=False.
                # decoder/bc_head/causal_mask 保留 factory init (不被 .encode() 触及; 内存浪费可接受).
                factory=lambda: RLTEncoderDecoder(
                    dim=self.cfg.model.encoder.dim,
                    n_image_tokens=self.cfg.model.encoder.n_image_tokens,
                    encoder_layers=self.cfg.model.encoder.encoder_layers,
                    decoder_layers=self.cfg.model.encoder.decoder_layers,
                    num_heads=self.cfg.model.encoder.num_heads,
                    # MUST match the warmup export: encoder.* SwiGLU shapes depend
                    # on ffn_inner_dim, and load is strict=False (a mismatch would
                    # SILENTLY drop the encoder weights → broken z_rl).
                    ffn_inner_dim=self.cfg.model.encoder.ffn_inner_dim,
                    bc_head_hidden_dim=0,  # online RL bc_head OFF
                ),
                load_ckpt_path=self._encoder_ckpt_path,
            ),
        }

    # ---- transition schema ----
    def transition_schema(self) -> TransitionSchema:
        m = self.cfg.model
        h = self.cfg.hyperparams
        z_rl_dim = m.encoder.dim
        proprio_dim = m.actor.proprio_dim
        acd = self._action_chunk_dim
        cache_semantics_version = "rlt-td3-adr0041-v1"
        if self._action_output_limit > 0.0:
            cache_semantics_version += f"-action-support-{self._action_output_limit:g}"
        if getattr(h, "critical_section_filter_enabled", False):
            raw_idx = int(h.critical_section_raw_state_index)
            raw_min = float(h.critical_section_raw_state_min)
            critical_suffix = f"-critical-raw-{raw_idx}-gt-{raw_min:g}"
            cache_semantics_version += critical_suffix
        extras = {
            "per_alpha": self.cfg.hyperparams.per_alpha,
            # Field names stay stable; this version restores base-policy
            # ref_action for human rows and gives bc_target_action the human
            # command. Older caches lost that base reference and must
            # fail loudly instead of loading under the new algorithm.
            "cache_semantics_version": cache_semantics_version,
        }
        if getattr(m, "base_policy_backend", "torch") == "jax":
            cache_semantics_version += f"-image-{JAX_V2_IMAGE_PREPROCESS_ABI}"
            extras["cache_semantics_version"] = cache_semantics_version
            extras["image_preprocess_abi"] = JAX_V2_IMAGE_PREPROCESS_ABI
        return TransitionSchema(
            capacity=self.cfg.hyperparams.buffer_size,
            fields={
                "z_rl": FieldSpec(np.float32, (z_rl_dim,)),
                "proprio": FieldSpec(np.float32, (proprio_dim,)),
                "ref_action": FieldSpec(np.float32, (acd,)),
                "bc_target_action": FieldSpec(np.float32, (acd,)),
                "action": FieldSpec(np.float32, (acd,)),
                "reward": FieldSpec(np.float32, ()),
                "done": FieldSpec(np.float32, ()),
                "critic_mask": FieldSpec(np.float32, ()),
                "bc_mask": FieldSpec(np.float32, ()),
                "z_rl_next": FieldSpec(np.float32, (z_rl_dim,)),
                "proprio_next": FieldSpec(np.float32, (proprio_dim,)),
                "ref_action_next": FieldSpec(np.float32, (acd,)),
                "teleop_mask": FieldSpec(np.float32, ()),
                "priority": FieldSpec(np.float32, ()),
            },
            extras=extras,
        )

    # ---- ingest ----
    def filter_ingest_transitions(
        self, transitions: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Keep only transitions inside the configured metric-space section."""
        h = self.cfg.hyperparams
        if not getattr(h, "critical_section_filter_enabled", False):
            return transitions

        raw_idx = int(h.critical_section_raw_state_index)
        raw_min = float(h.critical_section_raw_state_min)
        if raw_idx < 0:
            raise ValueError(
                "critical_section_raw_state_index must be non-negative, "
                f"got {raw_idx}"
            )

        kept: List[Dict[str, Any]] = []
        for transition in transitions:
            observations = transition.get("observations", {})
            if "state_raw" not in observations:
                raise ValueError(
                    "critical-section filtering requires "
                    "transition['observations']['state_raw']; update "
                    "x2robot_dataset_v2 to a version that preserves "
                    "unnormalized proprioception"
                )
            raw_state = np.asarray(observations["state_raw"], dtype=np.float32)
            if raw_state.ndim != 1 or raw_idx >= raw_state.shape[0]:
                raise ValueError(
                    "critical_section_raw_state_index is outside state_raw: "
                    f"index={raw_idx}, shape={raw_state.shape}"
                )
            value = raw_state[raw_idx]
            if not np.isfinite(value):
                raise ValueError(
                    "critical-section raw state must be finite: "
                    f"index={raw_idx}, value={value}"
                )
            # Keep threshold comparison in the source array's float32 domain.
            if value > np.float32(raw_min):
                kept.append(transition)

        logger.info(
            "[critical-section] raw_state[%d] > %.6g: kept=%d dropped=%d",
            raw_idx,
            raw_min,
            len(kept),
            len(transitions) - len(kept),
        )
        return kept

    def ingest_step(
        self,
        transitions: List[Dict[str, Any]],
        models: Dict[str, nn.Module],
    ) -> Dict[str, np.ndarray]:
        """RLT-specific ingest: sub-batched extractor + encoder forward over all N
        transitions from one episode, returns buffer-ready dict.

        Input ``transitions``: list of N dicts from
        ``EpisodeTransitionBuilder.build()`` (algorithm-agnostic SL-style).

        Output dict has (N, *) leading dim and matches ``transition_schema()``
        exactly so trainer can call ``buffer.push_batch(**ret)``.

        Sub-batching: episodes can hit N=50-300 transitions; running 200+ samples
        of the base policy (~5.2B VLA + 3 cameras) through a single transformer
        forward guarantees OOM. Adapter chunks the N transitions internally by
        ``cfg.hyperparams.ingest_mini_batch_size`` and concats results — outer
        contract (transitions list in, N-row dict out) is unchanged.

        Base policy 先为每个状态产生 reference；human intervention
        transition 再以 executed human action 替换 effective reference。行为来源
        和 reward supervision 必须由 dataset 显式提供，不从 tag/reward 值猜测。

        Assumption: all N transitions in this call belong to the same episode
        and therefore share one instruction. Current datasets are single-task
        single-instruction so this holds; if multi-task episodes are introduced,
        this assertion will catch them at the boundary so the per-step
        instruction path can be wired through ``_build_wallx_batch`` instead.
        """
        if not transitions:
            return {}

        N = len(transitions)
        bs = self.cfg.hyperparams.ingest_mini_batch_size
        if bs <= 0:
            raise ValueError("ingest_mini_batch_size must be positive")
        instruction = transitions[0]["instruction"]
        if any(t["instruction"] != instruction for t in transitions):
            raise ValueError(
                "ingest_step assumes one instruction per episode; "
                "got mixed instructions in the same transitions list"
            )

        # Lazy device guard: move extractor to the same device as the encoder
        # on first ingest call (DDP path; real device via next(parameters())).
        if not self._extractor_on_device:
            dev = next(models["encoder"].parameters()).device
            self._extractor.to(dev)
            self._extractor_on_device = True

        # The champion (5.2B) forward dominates ingest (~90%). next_obs[i]'s frame is
        # chunk_size ahead == a LATER transition's obs frame (next_frame_idx equals some
        # transition's frame_idx), so forwarding obs and next_obs separately for every
        # transition ~doubles the work. Instead forward the champion ONCE per UNIQUE
        # frame (obs ∪ next); each transition's obs/next then reuse that frame's result.
        # z_images are deterministic → exact reuse; ref_actions are a per-frame stochastic
        # sample, reused consistently for that frame. Local measurements showed
        # z_rl reuse numerically equivalent to a direct forward (cosine 0.9997).
        if not all("next_frame_idx" in t for t in transitions):
            raise KeyError(
                "ingest_step requires 'next_frame_idx' on every transition for "
                "frame-dedup ingest; EpisodeTransitionBuilder must emit it."
            )
        obs_keys = [int(t["frame_idx"]) for t in transitions]
        next_keys = [int(t["next_frame_idx"]) for t in transitions]
        # unique raw-frame index -> a representative observation for that frame
        # (same index == same raw frame == identical observation).
        frame_obs: Dict[int, Any] = {}
        for i, t in enumerate(transitions):
            frame_obs.setdefault(obs_keys[i], t["observations"])
            frame_obs.setdefault(next_keys[i], t["next_observations"])
        uniq_keys = list(frame_obs.keys())

        # Champion+encoder forward over the UNIQUE frames. Each sub-batch's
        # _build_wallx_batch (CPU: np.stack + normalize + H2D, ~15% of ingest wall on
        # long episodes) is prefetched on a bg thread so it overlaps the PREVIOUS
        # sub-batch's GPU forward — the build is CPU/GIL-releasing and the champion runs
        # on the SMs, so they proceed concurrently. Deterministic build => order-
        # independent, numerically identical to a serial loop. Results are kept as
        # per-sub-batch tensors and torch.cat'd (NOT scattered into a per-frame dict) so
        # the downstream obs/next expansion is a single vectorized gather (see below).
        z_parts: List[torch.Tensor] = []
        ref_parts: List[torch.Tensor] = []
        _sub_chunks = [uniq_keys[s : s + bs] for s in range(0, len(uniq_keys), bs)]
        _batch_q: "queue.Queue" = queue.Queue(maxsize=2)

        def _build_producer():
            for _sk in _sub_chunks:
                valid_rows = len(_sk)
                # Keep the XLA/JAX-facing shape static. A variable tail causes a
                # fresh compilation for every distinct episode remainder and stalls
                # the other DDP ranks at the next collective. Repeated rows are
                # discarded immediately after the forward.
                padded_keys = _sk + [_sk[-1]] * (bs - valid_rows)
                _batch_q.put(
                    (
                        self._build_wallx_batch(
                            [frame_obs[k] for k in padded_keys],
                            instruction=instruction,
                        ),
                        valid_rows,
                    )
                )
            _batch_q.put(None)

        _builder_thread = threading.Thread(target=_build_producer, daemon=True)
        _builder_thread.start()
        while True:
            built = _batch_q.get()
            if built is None:
                break
            batch, valid_rows = built
            with torch.no_grad():
                ext = self._extractor.extract_image_embeddings_and_sample_ref(
                    batch, sample_seed=None  # STOCHASTIC (I2)
                )
                # Clone out of the XLA/graph output buffer before the next forward
                # overwrites it, then encode.
                z_rl_b = models["encoder"].encode(ext["z_images"].clone())
                ref_b = ext["ref_actions"].clone()
            z_parts.append(z_rl_b[:valid_rows])
            ref_parts.append(ref_b[:valid_rows])
        _builder_thread.join()
        # rows aligned with uniq_keys order: (U, z_dim) and (U, H, max_action_dim)
        Z_uniq = torch.cat(z_parts, dim=0)
        R_uniq = torch.cat(ref_parts, dim=0)

        # Ingest progress: transitions ingested + frame-dedup ratio.
        logger.info(
            f"[ingest] N={N} transitions | unique_frames={len(uniq_keys)} "
            f"(dedup {2 * N}->{len(uniq_keys)})"
        )

        # Vectorized unique-frame -> per-transition expansion: map each transition's
        # obs/next raw-frame index to its row in Z_uniq/R_uniq, then ONE GPU index_select
        # per stack (replaces 4x N-element python dict-lookup + torch.stack, ~14% of
        # ingest wall-time on long episodes). Numerically identical: same rows, only the
        # gather mechanism changes.
        row_of = {k: r for r, k in enumerate(uniq_keys)}
        obs_rows = torch.as_tensor(
            [row_of[k] for k in obs_keys], dtype=torch.long, device=Z_uniq.device
        )
        next_rows = torch.as_tensor(
            [row_of[k] for k in next_keys], dtype=torch.long, device=Z_uniq.device
        )
        z_rl = Z_uniq.index_select(0, obs_rows)
        z_rl_next = Z_uniq.index_select(0, next_rows)
        # ref_action: slice max_action_dim → dataset action_dim then flatten
        base_ref_action = self._process_ref_action(
            R_uniq.index_select(0, obs_rows)
        )  # (N, H*action_dim)
        base_ref_action_next = self._process_ref_action(
            R_uniq.index_select(0, next_rows)
        )

        # Per-transition stacks (numpy)
        proprio_dim = self.cfg.model.actor.proprio_dim
        proprio = np.stack(
            [t["observations"]["state"][:proprio_dim] for t in transitions]
        ).astype(np.float32)
        proprio_next = np.stack(
            [t["next_observations"]["state"][:proprio_dim] for t in transitions]
        ).astype(np.float32)
        # action chunks: Builder gives (H, action_dim); flatten to (H*action_dim,)
        actions = np.stack([t["action"].reshape(-1) for t in transitions]).astype(
            np.float32
        )
        actions = self._clip_to_action_support(actions)
        rewards = np.array([t["reward"] for t in transitions], dtype=np.float32)
        dones = np.array([t["done"] for t in transitions], dtype=np.float32)
        (
            ref_action,
            ref_action_next,
            bc_target_action,
            teleop_mask,
            bc_mask,
            critic_mask,
        ) = self._build_references_and_bc_targets(
            transitions,
            base_ref_action,
            base_ref_action_next,
            actions,
        )
        priority = self._initial_priorities(rewards, teleop_mask)

        return {
            # .float() before .numpy() because bf16 (output of bf16 encoder/base policy)
            # is not a numpy-supported dtype. Buffer storage is fp32 regardless.
            "z_rl": z_rl.detach().float().cpu().numpy().astype(np.float32),
            "proprio": proprio,
            "ref_action": ref_action,
            "bc_target_action": bc_target_action,
            "action": actions,
            "reward": rewards,
            "done": dones,
            "critic_mask": critic_mask,
            "bc_mask": bc_mask,
            "z_rl_next": z_rl_next.detach().float().cpu().numpy().astype(np.float32),
            "proprio_next": proprio_next,
            "ref_action_next": ref_action_next,
            "teleop_mask": teleop_mask,
            "priority": priority,
        }

    def _build_wallx_batch(
        self, observations_list: List[Dict[str, Any]], instruction: str
    ) -> Dict[str, Any]:
        """Stack N per-transition observations into wall-x ``batch["obs"]`` format
        consumable by the base policy via ``convert_wallx_to_observation`` (raw branch).

        Images: raw uint8 (T,H,W,3) per camera from MP4 decode → torch float32
        ``(B, C, H, W)`` in ``[-1, 1]``. Two reasons to do this here:
        - Pi 0.5's ``preprocess_observation_pytorch.resize_with_pad_torch ->
          F.interpolate`` is not implemented for Byte (uint8 → resize fails).
        - SigLIP patch_embedding is a conv2d expecting NCHW; ``convert_wallx_to_observation``
          with mode='train' (which ``extract_image_embeddings_and_sample_ref``
          uses) bypasses the per-image normalize / permute path. Doing both
          conversions here keeps the SigLIP [-1, 1] / channels-first invariant
          at the layer boundary the adapter owns.
        """
        N = len(observations_list)
        # Stack frames per camera into (N, C, H, W) float in [-1, 1]
        cam_names = list(observations_list[0]["frames"].keys())
        image_tensors = {}
        for cam in cam_names:
            stacked = np.stack(
                [obs["frames"][cam] for obs in observations_list]
            )  # (N, H, W, 3) uint8
            img = torch.from_numpy(stacked).float()
            if img.max() > 1.0:
                img = img / 255.0
            img = img * 2.0 - 1.0  # SigLIP expects [-1, 1]
            img = img.permute(0, 3, 1, 2).contiguous()  # NHWC → NCHW
            image_tensors[cam] = img

        # Stack state into (N, state_dim)
        state_stacked = np.stack([obs["state"] for obs in observations_list]).astype(
            np.float32
        )

        return {
            "obs": {
                **image_tensors,
                "agent_pos": torch.from_numpy(state_stacked),
                "instruction": [instruction] * N,
            },
        }

    def _process_ref_action(self, raw_ref: torch.Tensor) -> np.ndarray:
        """Base policy returns (N, H, max_action_dim=32); slice to dataset action_dim
        then flatten to (N, H*action_dim).

        .float() before .numpy() because base policy runs bf16 (numpy doesn't accept).
        """
        sliced = raw_ref[..., : self.cfg.model.actor.action_dim]  # (N, H, action_dim)
        flat = sliced.reshape(-1, self._action_chunk_dim)  # (N, H*action_dim)
        ref_action = flat.detach().float().cpu().numpy().astype(np.float32)
        return self._clip_to_action_support(ref_action)

    def _clip_to_action_support(self, action: np.ndarray) -> np.ndarray:
        """Preserve normalized actions through +/-limit and bound true outliers."""
        if self._action_output_limit <= 0.0:
            return action
        return np.clip(
            action, -self._action_output_limit, self._action_output_limit
        ).astype(np.float32, copy=False)

    @staticmethod
    def _binary_transition_field(
        transitions: List[Dict[str, Any]], key: str, default: float
    ) -> np.ndarray:
        values = np.empty((len(transitions),), dtype=np.float32)
        for i, transition in enumerate(transitions):
            try:
                value = float(transition.get(key, default))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"transition {i} has invalid {key}") from exc
            if value not in {0.0, 1.0}:
                raise ValueError(
                    f"transition {i} {key} must be binary 0/1, got {value}"
                )
            values[i] = value
        return values

    def _build_references_and_bc_targets(
        self,
        transitions: List[Dict[str, Any]],
        base_ref_action: np.ndarray,
        base_ref_action_next: np.ndarray,
        actions: np.ndarray,
    ) -> Tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        """Build actor references, BC targets, and explicit loss masks.

        The deployed actor always receives the frozen base-policy action as its
        reference, so training keeps that same conditioning for both current and
        next states. Human intervention changes the executed behavior action and
        the BC supervision target, but not the actor input. ``critic_mask`` comes
        from reward provenance; a numerically zero reward can still be trusted.
        """
        teleop_mask = self._binary_transition_field(transitions, "teleop_mask", 0.0)
        bc_mask = self._binary_transition_field(transitions, "bc_mask", 1.0)
        critic_mask = self._binary_transition_field(transitions, "critic_mask", 1.0)
        bc_target_action = base_ref_action.copy()
        human = teleop_mask > 0.5
        bc_target_action[human] = actions[human]
        return (
            base_ref_action.astype(np.float32),
            base_ref_action_next.astype(np.float32),
            bc_target_action.astype(np.float32),
            teleop_mask,
            bc_mask,
            critic_mask,
        )

    def _initial_priorities(
        self, rewards: np.ndarray, teleop_mask: np.ndarray
    ) -> np.ndarray:
        """Initial PER priorities for sparse-release and human critical samples.

        TD-error PER will update these after the first gradient pass.  The goal
        here is only to make rare release/takeover windows enter early batches
        often enough for the critic and actor BC loss to see them.
        """
        h = self.cfg.hyperparams
        priority = np.ones_like(rewards, dtype=np.float32)
        release_w = max(0, int(getattr(h, "release_priority_window", 0)))
        critical_w = max(0, int(getattr(h, "critical_priority_window", 0)))
        pos_scale = max(1.0, float(getattr(h, "release_priority_scale", 1.0)))
        neg_scale = max(
            1.0, float(getattr(h, "negative_release_priority_scale", pos_scale))
        )
        critical_scale = max(1.0, float(getattr(h, "critical_priority_scale", 1.0)))

        for i, r in enumerate(rewards):
            if abs(float(r)) <= _REWARD_EPS:
                continue
            crit_start = max(0, i - critical_w)
            priority[crit_start : i + 1] = np.maximum(
                priority[crit_start : i + 1], critical_scale
            )
            rel_start = max(0, i - release_w)
            scale = pos_scale if r > _REWARD_EPS else neg_scale
            priority[rel_start : i + 1] = np.maximum(priority[rel_start : i + 1], scale)
        if teleop_mask.size:
            priority[teleop_mask > 0.5] = np.maximum(
                priority[teleop_mask > 0.5], critical_scale
            )
        return priority.astype(np.float32)

    # ---- train losses ----
    def _bc_l2_sum_weighted(
        self,
        a_new: torch.Tensor,
        ref: torch.Tensor,
        sample_weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """l2_sum_weighted BC reg (unbounded mode).

        Per-joint inverse-variance weighted sum-of-squared-diff, mean across batch.
        When ``bc_normalize_joints=True`` the configured per-joint weights are
        mean-1 normalized (so overall BC scale is invariant to the weight vector's
        magnitude) and applied across the joint dim. The unit-weight default is
        mathematically identical to a plain l2_sum (true no-op) until real
        inverse-variance weights are pasted into config after warmup episodes
        are collected.
        """
        h = self.cfg.hyperparams
        B = a_new.shape[0]
        diff3 = (a_new - ref).reshape(B, self._action_horizon, self._action_dim)
        if getattr(h, "bc_normalize_joints", False):
            w = self._bc_joint_weights.to(diff3.device)
            w = w / w.mean()
        else:
            w = torch.ones(self._action_dim, device=diff3.device)
        per_sample = (diff3.pow(2) * w).sum(dim=(1, 2))
        if sample_weights is not None:
            sample_weights = sample_weights.to(
                per_sample.device, dtype=per_sample.dtype
            )
            sample_weights = sample_weights.reshape(-1)
            denom = sample_weights.sum().clamp_min(1e-6)
            return (per_sample * sample_weights).sum() / denom
        return per_sample.mean()

    def compute_critic_loss(
        self,
        sample: dict,
        models: Dict[str, nn.Module],
        global_step: int,
    ) -> CriticStepResult:
        """Critic per-step loss (off-policy critic 永不 delayed; 每步必产)."""
        h = self.cfg.hyperparams
        critic = models["critic"]
        tgt_actor = models["target_actor"]
        tgt_critic = models["target_critic"]

        with torch.no_grad():
            # TD3 target policy smoothing: deterministic target actor + clipped Gaussian
            # with std=sigma_target. **不可以** 用 ``tgt_actor.sample()`` 因为它内部
            # 已经加 fixed_sigma 噪声 — 会与下面的 sigma_target clipped noise 叠加
            # 双倍噪声, 与参考实现的行为不符。
            a_next = tgt_actor(
                sample["z_rl_next"], sample["proprio_next"], sample["ref_action_next"]
            )
            noise = torch.clamp(
                torch.randn_like(a_next) * h.sigma_target,
                -h.noise_clip,
                h.noise_clip,
            )
            a_next_smooth = a_next + noise
            target_action_clip = float(getattr(h, "target_action_clip", 0.0) or 0.0)
            if target_action_clip > 0.0:
                a_next_smooth = torch.clamp(
                    a_next_smooth, -target_action_clip, target_action_clip
                )
            q1_next, q2_next = tgt_critic(
                sample["z_rl_next"], sample["proprio_next"], a_next_smooth
            )
            q_target = sample["reward"] + (
                1 - sample["done"]
            ) * self._gamma_c * torch.min(q1_next, q2_next)

        q1, q2 = critic(sample["z_rl"], sample["proprio"], sample["action"])
        td1 = q_target - q1
        td2 = q_target - q2
        is_w = sample.get("is_weights", torch.ones_like(td1))
        critic_mask = sample.get("critic_mask", torch.ones_like(td1)).reshape(-1)
        critic_mask = critic_mask.to(td1.device, dtype=td1.dtype)
        loss_w = is_w.reshape(-1).to(td1.device, dtype=td1.dtype) * critic_mask
        denom = loss_w.sum().clamp_min(1e-6)
        critic_loss = (loss_w * (td1**2 + td2**2)).sum() / denom
        raw_td_errors = (q_target - torch.min(q1, q2)).abs()
        # PER must not forget sparse release or human-anchor rows once their TD
        # error becomes small.  ``sample["priority"]`` is the immutable ingest
        # floor in v3 caches; old v2 caches accidentally persisted mutable PER
        # values there, so also reconstruct the essential event floors directly
        # from reward/teleop fields.  Clamp stored values to configured floors so
        # a legacy outlier cannot become a permanent sampling hot spot.
        pos_floor = max(1.0, float(getattr(h, "release_priority_scale", 1.0)))
        neg_floor = max(
            1.0, float(getattr(h, "negative_release_priority_scale", pos_floor))
        )
        teleop_floor = max(1.0, float(getattr(h, "critical_priority_scale", 1.0)))
        priority_floor = torch.zeros_like(raw_td_errors)
        if "priority" in sample:
            stored_floor = (
                sample["priority"]
                .reshape(-1)
                .to(raw_td_errors.device, dtype=raw_td_errors.dtype)
            )
            # A valid immutable floor is one of the configured discrete scales.
            # This also recovers still-intact floors from legacy v2 caches while
            # rejecting arbitrary mutable TD errors that occupied the same key.
            for configured_floor in {pos_floor, neg_floor, teleop_floor}:
                if configured_floor <= 1.0:
                    continue
                matches = torch.isclose(
                    stored_floor,
                    torch.full_like(stored_floor, configured_floor),
                    rtol=1e-5,
                    atol=1e-5,
                )
                priority_floor = torch.where(
                    matches,
                    torch.full_like(priority_floor, configured_floor),
                    priority_floor,
                )
        rewards = sample["reward"].reshape(-1).to(raw_td_errors.device)
        if pos_floor > 1.0:
            priority_floor = torch.where(
                rewards > _REWARD_EPS,
                torch.full_like(priority_floor, pos_floor),
                priority_floor,
            )
        if neg_floor > 1.0:
            priority_floor = torch.where(
                rewards < -_REWARD_EPS,
                torch.full_like(priority_floor, neg_floor),
                priority_floor,
            )
        if "teleop_mask" in sample:
            teleop_mask = sample["teleop_mask"].reshape(-1).to(raw_td_errors.device)
            if teleop_floor > 1.0:
                priority_floor = torch.where(
                    teleop_mask > 0.5,
                    torch.maximum(
                        priority_floor, torch.full_like(priority_floor, teleop_floor)
                    ),
                    priority_floor,
                )
        td_errors = torch.where(
            critic_mask > 0.5,
            torch.maximum(raw_td_errors, priority_floor),
            # BC-only rows do not train the critic, but actor BC shares this PER
            # sampler. Retain their immutable teleop/release floor so curated
            # human data is not starved after its first sampled batch.
            priority_floor,
        )

        # Observability only: all tensors are detached, so these diagnostics do
        # not alter the loss graph, optimizer, PER update, or sampling behavior.
        # ``td_error_mean`` remains the floor-adjusted PER priority for backward
        # compatibility; ``raw_td_error_*`` exposes the Bellman residual itself.
        with torch.no_grad():
            valid = critic_mask.detach().reshape(-1) > 0.5
            q_target_metric = q_target.detach().reshape(-1)
            q1_metric = q1.detach().reshape(-1)
            q2_metric = q2.detach().reshape(-1)
            raw_td_metric = raw_td_errors.detach().reshape(-1)
            floor_metric = priority_floor.detach().reshape(-1)
            priority_metric = td_errors.detach().reshape(-1)
            reward_metric = rewards.detach().reshape(-1)
            is_weight_metric = (
                is_w.detach()
                .reshape(-1)
                .to(q_target_metric.device, dtype=q_target_metric.dtype)
            )

            def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> float:
                selected = values[mask]
                return float(selected.mean().item()) if selected.numel() else 0.0

            def _masked_std(values: torch.Tensor, mask: torch.Tensor) -> float:
                selected = values[mask]
                return (
                    float(selected.std(unbiased=False).item())
                    if selected.numel()
                    else 0.0
                )

            def _masked_quantile(
                values: torch.Tensor, mask: torch.Tensor, q: float
            ) -> float:
                selected = values[mask]
                return (
                    float(torch.quantile(selected, q).item())
                    if selected.numel()
                    else 0.0
                )

            def _explained_variance(
                pred: torch.Tensor,
                target: torch.Tensor,
                mask: torch.Tensor,
                weights: Optional[torch.Tensor] = None,
            ) -> Tuple[float, float]:
                pred = pred[mask]
                target = target[mask]
                if pred.numel() == 0:
                    return 0.0, 0.0
                if weights is None:
                    weights = torch.ones_like(target)
                else:
                    weights = weights[mask].to(target.dtype).clamp_min(0.0)
                weight_sum = weights.sum()
                if float(weight_sum.item()) <= 1e-12:
                    return 0.0, 0.0
                target_mean = (weights * target).sum() / weight_sum
                residual = target - pred
                residual_mean = (weights * residual).sum() / weight_sum
                target_var = (
                    weights * (target - target_mean).square()
                ).sum() / weight_sum
                residual_var = (
                    weights * (residual - residual_mean).square()
                ).sum() / weight_sum
                if float(target_var.item()) <= 1e-12:
                    return 0.0, 0.0
                return float((1.0 - residual_var / target_var).item()), 1.0

            critic_ev_q1, critic_ev_valid = _explained_variance(
                q1_metric, q_target_metric, valid
            )
            critic_ev_q2, _ = _explained_variance(q2_metric, q_target_metric, valid)
            critic_ev_q1_is, critic_ev_is_valid = _explained_variance(
                q1_metric, q_target_metric, valid, is_weight_metric
            )
            critic_ev_q2_is, _ = _explained_variance(
                q2_metric, q_target_metric, valid, is_weight_metric
            )
            positive = valid & (reward_metric > _REWARD_EPS)
            negative = valid & (reward_metric < -_REWARD_EPS)
            zero_reward = valid & ~(positive | negative)
            valid_count = valid.float().sum().clamp_min(1.0)
            floor_nonzero = valid & (floor_metric > 0.0)
            floor_active = valid & (floor_metric >= raw_td_metric)
            critic_metrics = {
                "critic_ev_q1": critic_ev_q1,
                "critic_ev_q2": critic_ev_q2,
                "critic_ev_q1_is_weighted": critic_ev_q1_is,
                "critic_ev_q2_is_weighted": critic_ev_q2_is,
                "critic_ev_valid": critic_ev_valid,
                "critic_ev_is_weighted_valid": critic_ev_is_valid,
                "q_target_mean": _masked_mean(q_target_metric, valid),
                "q_target_std": _masked_std(q_target_metric, valid),
                "q1_std": _masked_std(q1_metric, valid),
                "q2_std": _masked_std(q2_metric, valid),
                "raw_td_error_mean": _masked_mean(raw_td_metric, valid),
                "raw_td_error_p50": _masked_quantile(raw_td_metric, valid, 0.50),
                "raw_td_error_p90": _masked_quantile(raw_td_metric, valid, 0.90),
                "raw_td_error_p99": _masked_quantile(raw_td_metric, valid, 0.99),
                "raw_td_error_max": (
                    float(raw_td_metric[valid].max().item()) if valid.any() else 0.0
                ),
                "raw_td_error_pos_mean": _masked_mean(raw_td_metric, positive),
                "raw_td_error_neg_mean": _masked_mean(raw_td_metric, negative),
                "raw_td_error_zero_mean": _masked_mean(raw_td_metric, zero_reward),
                "critic_reward_pos_frac": float(
                    positive.float().sum().item() / valid_count.item()
                ),
                "critic_reward_neg_frac": float(
                    negative.float().sum().item() / valid_count.item()
                ),
                "critic_reward_zero_frac": float(
                    zero_reward.float().sum().item() / valid_count.item()
                ),
                "priority_floor_nonzero_frac": float(
                    floor_nonzero.float().sum().item() / valid_count.item()
                ),
                "priority_floor_active_frac": float(
                    floor_active.float().sum().item() / valid_count.item()
                ),
                "per_priority_mean": float(priority_metric.mean().item()),
            }

        return CriticStepResult(
            loss=critic_loss,
            td_errors=td_errors,
            metrics={
                "critic_loss": critic_loss.item(),
                "q1_mean": q1.mean().item(),
                "q_abs_max": torch.maximum(q1.abs().max(), q2.abs().max()).item(),
                "q_target_abs_max": q_target.abs().max().item(),
                "twin_q_gap_mean": (q1 - q2).abs().mean().item(),
                "td_error_mean": td_errors.mean().item(),
                "priority_floor_mean": priority_floor.mean().item(),
                "critic_mask_frac": float((critic_mask > 0.5).float().mean().item()),
                **critic_metrics,
            },
        )

    def _actor_q_objective(
        self,
        q1_new: torch.Tensor,
        critic_mask: Optional[torch.Tensor],
        global_step: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build the exact masked/scaled Q term used by the actor update."""
        h = self.cfg.hyperparams
        q_mask = (
            torch.ones_like(q1_new) if critic_mask is None else critic_mask
        ).reshape(-1)
        q_mask = q_mask.to(q1_new.device, dtype=q1_new.dtype)
        q_denom = q_mask.sum()
        actor_q_scale = torch.zeros((), device=q1_new.device, dtype=q1_new.dtype)
        actor_q_raw_loss = q1_new.sum() * 0.0
        if q_denom.item() > 0.0:
            q_masked_mean = (q1_new.reshape(-1) * q_mask).sum() / q_denom
            actor_q_raw_loss = -q_masked_mean
            q_start = int(getattr(h, "actor_q_start_step", 0) or 0)
            if global_step >= q_start:
                if bool(getattr(h, "normalize_actor_q_loss", False)):
                    q_abs_mean = (q1_new.reshape(-1).abs() * q_mask).sum() / q_denom
                    alpha = float(getattr(h, "actor_q_normalization_alpha", 2.5))
                    actor_q_scale = alpha / q_abs_mean.detach().clamp_min(1e-6)
                else:
                    actor_q_scale = torch.ones_like(actor_q_scale)
            actor_q_loss = actor_q_raw_loss * actor_q_scale
        else:
            # BC-only batches have no trusted critic target. Keep a connected
            # zero so the actor step is driven only by the BC term.
            actor_q_loss = q1_new.sum() * 0.0
        return actor_q_loss, actor_q_raw_loss, actor_q_scale, q_mask

    @staticmethod
    def _average_component_grads(
        grads: Tuple[Optional[torch.Tensor], ...],
        params: Tuple[torch.nn.Parameter, ...],
    ) -> Tuple[torch.Tensor, ...]:
        """Match DDP's averaged actor gradient without touching ``param.grad``."""
        averaged = []
        distributed = dist.is_available() and dist.is_initialized()
        world_size = dist.get_world_size() if distributed else 1
        for grad, param in zip(grads, params, strict=True):
            value = torch.zeros_like(param) if grad is None else grad.detach().clone()
            if distributed:
                dist.all_reduce(value, op=dist.ReduceOp.SUM)
                value.div_(world_size)
            averaged.append(value)
        return tuple(averaged)

    def _actor_gradient_diagnostics(
        self,
        sample: dict,
        actor: nn.Module,
        critic_fwd: nn.Module,
        global_step: int,
        actor_ref_action: torch.Tensor,
        bc_target: torch.Tensor,
        bc_weights: Optional[torch.Tensor],
    ) -> Dict[str, float]:
        """Measure Q-vs-weighted-BC influence in actor-parameter gradient space.

        A separate unwrapped forward keeps diagnostic ``autograd.grad`` calls
        independent from the DDP graph that is subsequently backpropagated for
        the real optimizer step. ``actor_ref_action`` is the exact already-masked
        reference used by the real update, so the diagnostic does not draw a
        second dropout mask. Component gradients are then explicitly averaged
        across ranks to reproduce the gradient DDP applies.
        """
        h = self.cfg.hyperparams
        actor_fwd = actor.module if isinstance(actor, DDP) else actor
        a_diag = actor_fwd(
            sample["z_rl"],
            sample["proprio"],
            actor_ref_action,
            dropout_prob=0.0,
        )
        q1_diag, _ = critic_fwd(sample["z_rl"], sample["proprio"], a_diag)
        q_loss, _, _, _ = self._actor_q_objective(
            q1_diag,
            sample.get("critic_mask"),
            global_step,
        )
        weighted_bc_loss = float(h.bc_reg_weight) * self._bc_l2_sum_weighted(
            a_diag,
            bc_target,
            bc_weights,
        )

        params = tuple(param for param in actor_fwd.parameters() if param.requires_grad)
        q_grads = torch.autograd.grad(
            q_loss,
            params,
            retain_graph=True,
            allow_unused=True,
        )
        weighted_bc_grads = torch.autograd.grad(
            weighted_bc_loss,
            params,
            allow_unused=True,
        )
        q_grads = self._average_component_grads(q_grads, params)
        weighted_bc_grads = self._average_component_grads(weighted_bc_grads, params)

        q_sq = sum(grad.float().square().sum() for grad in q_grads)
        bc_sq = sum(grad.float().square().sum() for grad in weighted_bc_grads)
        dot = sum(
            (q_grad.float() * bc_grad.float()).sum()
            for q_grad, bc_grad in zip(q_grads, weighted_bc_grads, strict=True)
        )
        q_norm = q_sq.sqrt()
        bc_norm = bc_sq.sqrt()
        denom = q_norm * bc_norm
        cosine = dot / denom if denom.item() > 0.0 else torch.zeros_like(dot)
        return {
            "q_grad_norm": float(q_norm.item()),
            "weighted_bc_grad_norm": float(bc_norm.item()),
            "q_bc_grad_cosine": float(cosine.clamp(-1.0, 1.0).item()),
        }

    def compute_actor_loss(
        self,
        sample: dict,
        models: Dict[str, nn.Module],
        global_step: int,
    ) -> Optional[ActorStepResult]:
        """Actor per-step loss; TD3 delayed → 每 actor_update_interval 步才更新.

        ⚠ fresh forward: 不可复用 compute_critic_loss 阶段缓存的 q1/q2 (critic.step() 已 mutate
        critic 参数, 旧 graph 已 invalid).
        """
        h = self.cfg.hyperparams
        if global_step % h.actor_update_interval != 0:
            return None

        actor = models["actor"]
        critic = models["critic"]

        dropout_prob = float(np.random.uniform(h.ref_dropout_min, h.ref_dropout_max))
        # Draw the per-sample reference mask once. The real DDP forward and the
        # occasional unwrapped diagnostic forward must see the exact same actor
        # input; letting each forward draw independently biases q_bc_grad_cosine.
        actor_ref_action = sample["ref_action"]
        if dropout_prob > 0.0 and actor.training:
            ref_mask = (
                torch.rand(
                    actor_ref_action.shape[0],
                    1,
                    device=actor_ref_action.device,
                )
                > dropout_prob
            ).to(actor_ref_action.dtype)
            actor_ref_action = actor_ref_action * ref_mask
        # Route through __call__ → (DDP.)forward so a DDP-wrapped actor syncs
        # gradients. actor.forward_with_dropout(...) would AttributeError under DDP
        # (custom methods are not proxied); forward(..., dropout_prob=) is the
        # DDP-safe equivalent with identical dropout semantics.
        a_new = actor(
            sample["z_rl"],
            sample["proprio"],
            actor_ref_action,
            dropout_prob=0.0,
        )
        # Critic here only SCORES a_new for the actor objective — the critic is NOT
        # trained in the actor step (its grads are discarded, never .step()ed). Use
        # the UNWRAPPED critic so this forward does not go through DDP: only q1 is
        # consumed (q1_new, _), so under DDP the twin-Q head q2 would be flagged as
        # an unused parameter (find_unused_parameters=False → "Expected to have
        # finished reduction ... parameters that were not used" RuntimeError).
        # Gradients still flow back through the critic to a_new → actor; only the
        # actor's forward (above) goes through DDP, so actor grads sync correctly.
        critic_fwd = critic.module if isinstance(critic, DDP) else critic
        q1_new, _ = critic_fwd(sample["z_rl"], sample["proprio"], a_new)
        actor_q_loss, actor_q_raw_loss, actor_q_scale, q_mask = self._actor_q_objective(
            q1_new,
            sample.get("critic_mask"),
            global_step,
        )
        if getattr(h, "use_bc_target_action", True) and "bc_target_action" in sample:
            bc_target = sample["bc_target_action"]
        else:
            bc_target = sample["ref_action"]
        teleop_mask = sample.get("teleop_mask")
        bc_weights = sample.get("bc_mask")
        if bc_weights is not None:
            bc_weights = bc_weights.reshape(-1).float()
        teleop_frac = 0.0
        if teleop_mask is not None:
            teleop_mask = teleop_mask.reshape(-1)
            teleop_frac = float((teleop_mask > 0.5).float().mean().item())
            teleop_w = float(getattr(h, "bc_teleop_weight", 1.0))
            if teleop_w != 1.0:
                mult = 1.0 + (teleop_w - 1.0) * (teleop_mask > 0.5).float()
                bc_weights = mult if bc_weights is None else bc_weights * mult
        bc_reg = self._bc_l2_sum_weighted(a_new, bc_target, bc_weights)
        actor_loss = actor_q_loss + h.bc_reg_weight * bc_reg
        diagnostics_interval = int(
            getattr(h, "actor_gradient_diagnostics_interval", 0) or 0
        )
        if diagnostics_interval < 0:
            raise ValueError("actor_gradient_diagnostics_interval must be >= 0")
        gradient_metrics: Dict[str, float] = {}
        if diagnostics_interval and global_step % diagnostics_interval == 0:
            gradient_metrics = self._actor_gradient_diagnostics(
                sample,
                actor,
                critic_fwd,
                global_step,
                actor_ref_action,
                bc_target,
                bc_weights,
            )

        return ActorStepResult(
            loss=actor_loss,
            metrics={
                "actor_loss": actor_loss.item(),
                "actor_q_loss": actor_q_loss.item(),
                "actor_q_raw_loss": actor_q_raw_loss.item(),
                "actor_q_scale": actor_q_scale.item(),
                "actor_q_enabled": float(actor_q_scale.item() > 0.0),
                "actor_q_abs_max": q1_new.abs().max().item(),
                "actor_action_abs_max": a_new.abs().max().item(),
                "actor_base_action_rms": torch.sqrt(
                    torch.mean((a_new - sample["ref_action"]) ** 2)
                ).item(),
                "actor_q_mask_frac": float((q_mask > 0.5).float().mean().item()),
                "bc_reg": bc_reg.item(),
                "bc_teleop_frac": teleop_frac,
                **gradient_metrics,
            },
        )

    # ---- push payload ----
    def build_push_payload(
        self,
        models: Dict[str, nn.Module],
    ) -> Tuple[bytes, Dict[str, str]]:
        # Lazy compute encoder_hash on first call (init defers; dev/test envs may lack ckpt on disk).
        if self._encoder_hash is None:
            self._encoder_hash = self._compute_encoder_hash(self._encoder_ckpt_path)

        buf = io.BytesIO()
        torch.save(models["actor"].state_dict(), buf)
        body = buf.getvalue()

        extras = self.algo_extras()
        headers = {
            "Content-Type": "application/octet-stream",
            "X-Policy-Version": f"rlt-dual-policy-ckpt-{self._current_step}",
            "X-Model-Hash": hashlib.sha256(body).hexdigest(),
            "X-Algo-Extras": base64.b64encode(json.dumps(extras).encode()).decode(),
            # X-Weight-Version 由 CkptPusher.push_blocking 注入
        }
        return body, headers

    def algo_extras(self) -> Dict[str, Any]:
        return {
            "algorithm_type": "rlt_td3",
            "encoder_version": getattr(
                self.cfg.model, "encoder_version_tag", "unknown"
            ),
            "encoder_hash": (
                self._encoder_hash if self._encoder_hash is not None else ""
            ),
            "global_step": self._current_step,
            "exp_name": getattr(self.cfg.logging, "exp_name", "unknown"),
            "actor_action_output_limit": self._action_output_limit,
        }

"""Track A engine: wrap wall_x's ``MotChunkARPolicy`` verbatim.

Algorithm-side changes land in wall_x and take effect here on the next
deployment, same precedent as qwen2_5/qwen3_5's own ``wallx`` track. This is
also the one file in this family allowed to import wall_x (see this
package's import-boundary test) -- ``MotChunkARPolicy.step()`` IS the
denoising loop; this engine only sequences per-session calls into it.

One ``MotChunkARPolicy`` instance per session, not one shared instance:
``step()``'s own state (``_window``, ``_history_frames``, the lockstep
counters -- see wall_x's ``mot/policy.py::MotChunkARPolicy.reset()``
docstring) is per-episode, and a replica may hold several sessions'
episodes in flight at once (serving's own ``SESSION_KEY_FIELD``, resolved
per request, not per replica). Building a fresh policy per session is cheap:
``MotChunkARPolicy.__init__`` takes the loaded ``dit``/``action_tower``/
``vae``/``prompter``/schedulers/``action_branch_embedding`` as arguments
rather than loading them itself, so every session's policy shares the same
weight references and only its own ``_window``/``_history_frames`` differ.

``from_checkpoint`` stands the model up from a trained checkpoint directory
via wall_x's own seams:
``load_train_config_from_checkpoint`` (the checkpoint's own ``config.yml``
is the exact typed config training built this architecture from) for the
architecture, and ``pipe.load_partial_state_dict`` /
``_route_warmstart_into_pipe`` (routes ``mot_action_tower``/
``mot_proprio_encoder``/``mot_action_branch_embedding``, see that method's
own comment) for the trained weights. Same adapter-registry precedent
qwen2_5/qwen3_5's own wallx track uses (``ADAPTER_REGISTRY`` -> construct ->
warmstart); construct with an explicit ``policy_factory`` instead only when
bypassing a checkpoint entirely (e.g. a test double).
"""

from __future__ import annotations

import logging
import os

import torch

from harrix.common.session_state import SessionStateStore
from harrix.model_executors.vga_mot.contract import VgaMotEngine, VgaMotEngineOutput
from wall_x.model.vga.mot.policy import MotChunkARPolicy

logger = logging.getLogger(__name__)


def _checkpoint_facts(cfg, checkpoint_path: str) -> dict:
    """The MoT facts a checkpoint's own typed training config carries, in
    the vocabulary ``MotChunkARPolicy`` and ``VgaMotModelSpec`` use."""

    model_cfg = cfg.model
    data_cfg = getattr(cfg, "data", None)
    video_stride = getattr(data_cfg, "mot_video_stride", None)
    if video_stride is None:
        raise ValueError(
            f"checkpoint {checkpoint_path!r} config carries no data.mot_video_stride "
            "-- not an x2robot_v2 MoT training config; vga_mot cannot serve it"
        )
    event_zero_rope = bool(model_cfg.mot_event_zero_rope)
    history_stride = int(model_cfg.mot_history_stride or 0) or None
    video_rope_frame_stride = int(model_cfg.mot_video_rope_stride or 0) or None
    if event_zero_rope and (history_stride is None or video_rope_frame_stride is None):
        raise ValueError(
            f"checkpoint {checkpoint_path!r} was trained with "
            "model.mot_event_zero_rope=True but records no "
            "mot_history_stride/mot_video_rope_stride -- the RoPE anchor cannot "
            "be reconstructed; refusing to serve it under a guessed scheme"
        )
    return {
        "num_history_frames": int(model_cfg.mot_num_history_frames),
        "action_chunk_size": int(model_cfg.mot_action_chunk_size),
        "video_stride": int(video_stride),
        "video_attention_mask_mode": str(model_cfg.mot_video_attention_mask_mode),
        # A config without the field trained chunk-relative targets.
        "action_target_space": str(
            getattr(model_cfg, "mot_action_target_space", "chunk_relative")
        ),
        "event_zero_rope": event_zero_rope,
        "history_stride": history_stride,
        # Only meaningful under event_zero_rope; MotChunkARPolicy refuses it
        # otherwise, so it is withheld for a non-event-zero checkpoint.
        "video_rope_frame_stride": video_rope_frame_stride if event_zero_rope else None,
    }


def _checkpoint_global_step(checkpoint_path: str) -> int:
    """The step the checkpoint was saved at (its own ``global_step.pth``) --
    the text tower's text->video edge bias is a function of it."""
    path = os.path.join(checkpoint_path, "global_step.pth")
    if not os.path.isfile(path):
        raise ValueError(
            f"checkpoint {checkpoint_path!r} has no global_step.pth; the text tower's "
            "edge schedule cannot be reconstructed for serving."
        )
    payload = torch.load(path, map_location="cpu", weights_only=False)
    step = payload["global_step"] if isinstance(payload, dict) else payload
    return int(step)


def _require_equal(name: str, deployed, trained, trained_field: str, checkpoint_path: str) -> None:
    if int(deployed) != int(trained):
        raise ValueError(
            f"vga_mot {name}={deployed} (deployment/runtime) does not match the "
            f"checkpoint's own {trained_field}={trained} ({checkpoint_path!r}); the "
            "window geometry is a checkpoint fact, fix the deployment to match."
        )


class WallxEngine(VgaMotEngine):
    """Execute MoT chunk-AR through wall_x's ``MotChunkARPolicy``."""

    implementation = "wallx"

    def __init__(self, model_spec, *, policy_factory):
        self.model_spec = model_spec
        self.config = model_spec
        self._policy_factory = policy_factory
        self._sessions = SessionStateStore()
        self._execution_options = None
        self._video_plan_callback = None
        self._lockstep_batch = False
        self._compact_finished_slots = False
        self._cohort = None

    def configure_lockstep_batch(self, *, compact_finished_slots=False):
        """Opt-in synchronous simulator rounds; no live slot replacement."""
        self._lockstep_batch = True
        self._compact_finished_slots = bool(compact_finished_slots)

    def _infer_lockstep(self, prepared):
        samples = list(prepared.samples)
        keys = [s.session_key for s in samples]
        if not keys or len(set(keys)) != len(keys):
            raise ValueError('Lockstep batch requires nonempty distinct session keys')
        if self._cohort is None:
            policy = self._policy_factory()
            if self._execution_options is not None:
                policy.configure_execution(**self._execution_options)
            self._cohort = dict(keys=keys, active=set(keys), released=set(), policy=policy)
        cohort = self._cohort
        if cohort['released'] or not set(keys) <= cohort['active']:
            raise ValueError('Lockstep cohort cannot add/revive slots; reset the entire round first')
        cohort['active'] = set(keys)
        policy = cohort['policy']
        by_key = {s.session_key:s for s in samples}
        if (self._compact_finished_slots and len(keys) < len(cohort['keys'])
                and policy.needs_prefill()):
            retained = [i for i, k in enumerate(cohort['keys']) if k in by_key]
            policy.compact_finished_slots(retained)
            cohort['keys'] = [cohort['keys'][i] for i in retained]
            logger.info('compacted_finished_slots allocated=%d', len(retained))
        # Finished slots continue as dummy rows, keeping policy counters and KV
        # row identities stable. Their outputs are discarded, never scored.
        rows = [by_key.get(k, samples[0]) for k in cohort['keys']]
        lengths = {len(getattr(s, 'recent_frames', ())) for s in samples}
        if len(lengths) != 1:
            raise ValueError('Lockstep cohort has inconsistent recent observation lengths')
        recent = [torch.stack([s.recent_frames[i] for s in rows]).to(policy.device)
                  for i in range(next(iter(lengths)))]
        out = policy.step(torch.stack([s.obs_pixels for s in rows]).to(policy.device),
                          torch.stack([s.proprio_condition for s in rows]).to(policy.device),
                          [s.instruction for s in rows],
                          **({'recent_frames':recent} if recent else {}))
        indices = [cohort['keys'].index(k) for k in keys]
        logger.info('true_batch_forward active=%d allocated=%d',len(keys),len(rows))
        return VgaMotEngineOutput(normalized_actions=out['action'][indices],
                                  anchor=out['anchor'][indices])

    def configure_video_capture(self, callback):
        """Install before sessions are created; disabled by default."""
        self._video_plan_callback = callback

    def configure_execution(self, *, execution_steps: int, chunks_per_plan: int):
        """Set before serving; leave checkpoint shape/normalizers untouched."""
        if self._execution_options is not None:
            raise ValueError('execution options already configured')
        self._execution_options = dict(execution_steps=execution_steps, chunks_per_plan=chunks_per_plan)

    @classmethod
    def from_checkpoint(cls, model_spec):
        """Build a ``WallxEngine`` whose ``policy_factory`` builds a fresh
        ``MotChunkARPolicy`` from this checkpoint's weights (see this
        module's docstring for the two seams this composes)."""

        import os

        from wall_x.config.loader import load_train_config_from_checkpoint
        from wall_x.trainer.adapters import ADAPTER_REGISTRY, format_adapter_error

        checkpoint_path = model_spec.checkpoint_path
        cfg = load_train_config_from_checkpoint(checkpoint_path)
        if not cfg.model.mot_enabled:
            raise ValueError(
                f"checkpoint {checkpoint_path!r} was trained with "
                "model.mot_enabled=False; vga_mot cannot serve it"
            )

        adapter_cls = ADAPTER_REGISTRY.get(cfg.model_type)
        if adapter_cls is None:
            raise ValueError(format_adapter_error(cfg.model_type))

        # Everything below is a CHECKPOINT fact (the typed config training
        # built this architecture from), read back here and either handed
        # to the policy verbatim or checked against what the deployment/
        # runtime claimed -- never defaulted on this side.
        facts = _checkpoint_facts(cfg, checkpoint_path)
        _require_equal(
            "num_history_frames", model_spec.num_history_frames,
            facts["num_history_frames"], "model.mot_num_history_frames", checkpoint_path,
        )
        _require_equal(
            "action_chunk_size", model_spec.action_chunk_size,
            facts["action_chunk_size"], "model.mot_action_chunk_size", checkpoint_path,
        )
        _require_equal(
            "video_stride", model_spec.video_stride,
            facts["video_stride"], "data.mot_video_stride", checkpoint_path,
        )
        if (
            model_spec.video_attention_mask_mode is not None
            and model_spec.video_attention_mask_mode != facts["video_attention_mask_mode"]
        ):
            raise ValueError(
                f"checkpoint {checkpoint_path!r} was trained with "
                f"model.mot_video_attention_mask_mode="
                f"{facts['video_attention_mask_mode']!r}; the deployment names "
                f"{model_spec.video_attention_mask_mode!r}. It is a checkpoint fact -- "
                "drop the deployment's video_attention_mask_mode or set it to the "
                "checkpoint's value."
            )
        if model_spec.action_target_space != facts["action_target_space"]:
            # The spec's value came from the checkpoint's embedded stats
            # manifest (checkpoint_io labels it from the same training
            # config), so this can only disagree on a hand-edited checkpoint
            # -- exactly the case that must not be decoded on a guess.
            raise ValueError(
                f"checkpoint {checkpoint_path!r} config says model.mot_action_"
                f"target_space={facts['action_target_space']!r} but its embedded "
                f"stats manifest says {model_spec.action_target_space!r}; refusing "
                "to decode actions in a guessed space."
            )
        if model_spec.num_history_frames > 0 and facts["history_stride"] is None:
            logger.warning(
                "[vga_mot] checkpoint %r records no model.mot_history_stride, so "
                "the serving history cadence (chunks_per_prefill * "
                "action_chunk_size = %d env steps between retained frames) cannot "
                "be checked against the stride its data yml sampled history at.",
                checkpoint_path,
                model_spec.chunks_per_prefill * model_spec.action_chunk_size,
            )
        # MoT has no VLM processor/tokenizer of its own; VGAAdapter.
        # create_model ignores both arguments.
        model = adapter_cls(cfg=cfg, logger=None).create_model(None, None, cfg.model)

        # model_paths (fsdp_trainer.py's warmstart-at-construction path,
        # wired through WanTrainingModule.__init__) is not used here: it
        # exists for warm-STARTING a fresh training run from a video-only
        # ckpt, not for loading a MoT run's own finished weights. This
        # checkpoint's model.safetensors IS those finished weights (dit +
        # mot_action_tower + mot_proprio_encoder + mot_action_branch_embedding
        # together, see _route_warmstart_into_pipe's MoT routing), so it
        # loads as a second explicit step.
        model.pipe.load_partial_state_dict(
            os.path.join(checkpoint_path, "model.safetensors"),
            enable_action=True,
            init_action_from_dit_if_missing=False,
        )
        pipe = model.pipe
        pipe.requires_grad_(False)
        pipe.eval()
        pipe.to(device=model_spec.model_device)

        # Proprio conditioning (wall_x mot/policy.py's own optionality,
        # mirroring training's `if self.mot_proprio_encoder is not None`):
        # `pipe.mot_proprio_encoder` is None for a checkpoint trained without
        # `model.mot_proprio_dim` configured. When it IS present,
        # `MotChunkARPolicy.step()` feeds it whatever proprio it is given
        # verbatim and requires that value to ALREADY be the same z-scored
        # quantity training's own `mot_proprio_chunk_start` used (that
        # method's own docstring: "this class performs no normalization of
        # its own") -- preprocessing.py's proprio_normalizer-gated
        # normalization (VgaMotPreparedSample.proprio_condition) is what
        # supplies that, never this engine (which only runs the forward
        # pass, see model_executor_roles.py's contract).
        proprio_encoder = pipe.mot_proprio_encoder
        if proprio_encoder is not None and model_spec.proprio_normalizer is None:
            # Never serve without the statistics: for an arm-token checkpoint
            # the action tower's cross-attention K/V IS these proprio tokens,
            # so dropping them changes the model, silently. Fail here.
            raise ValueError(
                f"checkpoint {checkpoint_path!r} has a trained mot_proprio_encoder "
                "but no chunk-start proprio normalization statistics resolved for "
                f"dataset_type={model_spec.dataset_type!r} (no embedded resolved stats "
                "and no external stats file carrying the absolute proprio keys). "
                "Serving it without proprio conditioning would run a different model "
                "than was trained; supply the statistics instead."
            )

        # Event-caption text tower: built by the pipe whenever the
        # checkpoint's own config says mot_text_tower_enabled (its weights
        # are in model.safetensors), served in lockstep with the video
        # denoising unless the serving yml opts out (use_text_tower: false
        # = the checkpoint's own CFG-dropout mode, for A/B).
        text_tower = getattr(pipe, "mot_text_tower", None)
        text_edge_step = None
        if text_tower is not None and model_spec.use_text_tower:
            text_edge_step = _checkpoint_global_step(checkpoint_path)
            logger.info(
                "[vga_mot] serving the checkpoint's text tower (global step %d, "
                "text->video bias %s, decode mode %s)",
                text_edge_step, text_tower.edge_bias(text_edge_step), model_spec.text_decode_mode,
            )
        elif text_tower is not None:
            logger.info("[vga_mot] checkpoint has a text tower; use_text_tower=false, serving without it")
            text_tower = None

        action_context_chunks = getattr(cfg.model, "mot_action_context_chunks", None)
        history_clip = bool(getattr(cfg.model, "mot_history_clip", False))
        action_reads = str(getattr(cfg.model, "mot_action_reads", "memory"))

        def policy_factory():
            return MotChunkARPolicy(
                pipe.dit,
                pipe.mot_action_tower,
                pipe.vae,
                pipe.prompter,
                # The denoising grids come from the pipe's INFERENCE schedulers
                # (model.mot_*_inference_shift, falling back to the train shift
                # inside wall_x). A wall_x without them (earlier versions) only
                # has the train schedulers, which is what it served with.
                getattr(pipe, "mot_video_inference_scheduler", None)
                or pipe.mot_video_train_scheduler,
                getattr(pipe, "mot_action_inference_scheduler", None)
                or pipe.mot_action_train_scheduler,
                pipe.mot_action_branch_embedding.embedding,
                image_encoder=pipe.image_encoder if pipe.dit.has_image_input else None,
                proprio_encoder=proprio_encoder,
                # model.mot_proprio_route: "token_add" adds the encoded chunk-start proprio
                # to the noisy action tokens (the only route joint history accepts). Only
                # passed when set, so a wall_x without the argument keeps working.
                **(
                    {"proprio_route": "token_add"}
                    if str(getattr(cfg.model, "mot_proprio_route", "cross_attn")) == "token_add"
                    else {}
                ),
                chunks_per_prefill=model_spec.chunks_per_prefill,
                action_chunk_size=model_spec.action_chunk_size,
                # The checkpoint's OWN trained window span, read back from
                # its own config.yml -- never re-derived from
                # chunks_per_prefill (a deployment-yml serving-cadence knob;
                # `MotChunkARPolicy.__init__` fail-closes if
                # chunks_per_prefill * action_chunk_size exceeds it).
                action_horizon=int(cfg.model.mot_action_horizon),
                video_stride=model_spec.video_stride,
                num_history_frames=model_spec.num_history_frames,
                num_inference_steps=model_spec.num_inference_steps,
                video_attention_mask_mode=facts["video_attention_mask_mode"],
                # Checkpoint-carried RoPE scheme and its two strides: under
                # event_zero_rope the policy rebases history positions from
                # real elapsed env steps with exactly these numbers; passing
                # history_stride also arms the policy's own cadence check
                # (chunks_per_prefill * action_chunk_size == history_stride).
                event_zero_rope=facts["event_zero_rope"],
                history_stride=facts["history_stride"],
                video_rope_frame_stride=facts["video_rope_frame_stride"],
                text_tower=text_tower,
                text_edge_step=text_edge_step,
                text_decode_mode=model_spec.text_decode_mode,
                # Checkpoint-carried: chunk n's action tokens read the obs
                # blocks of chunks <= n and the decoded chunks < n of the
                # same window (the policy keeps both per session).
                action_chunk_causal=bool(getattr(cfg.model, "mot_action_chunk_causal", False)),
                # Checkpoint-carried: the obs blocks observed so far in the
                # window go through the video tower at t=0 once per chunk and
                # chunk n reads the blocks of chunks <= n.
                clean_obs_context=bool(getattr(cfg.model, "mot_clean_obs_context", False)),
                joint_history_chunks=int(getattr(cfg.model, "mot_joint_history_chunks", 0)),
                # Checkpoint-carried: the previous window's raw frames (every
                # history_stride env steps) are the visual history, encoded
                # as one clip; the client must attach them (recent_views).
                # Passed only when set so a wall_x without the flag still
                # serves every other checkpoint.
                **({"history_clip": True} if history_clip else {}),
                # Checkpoint-carried: what the noisy chunk reads from the joint
                # memory (own observation only, or the whole memory).
                **({"action_reads": action_reads} if action_reads != "memory" else {}),
                # model.mot_rolling_context / mot_context_actions: every chunk's past
                # is the clip ending at that chunk, rebuilt per call (wall_x
                # mot/rolling_context.py). Checkpoint facts; only passed when set,
                # so a wall_x without the arguments keeps working.
                **(
                    {
                        "rolling_context": True,
                        "context_actions": bool(
                            getattr(cfg.model, "mot_context_actions", False)
                        ),
                        # mot_action_context_chunks: the action expert's clip
                        # covers only the last that many chunks (None = the
                        # whole window). Only passed when the checkpoint sets it.
                        **(
                            {"action_context_chunks": int(action_context_chunks)}
                            if action_context_chunks is not None
                            else {}
                        ),
                    }
                    if bool(getattr(cfg.model, "mot_rolling_context", False))
                    else {}
                ),
            )

        return cls(model_spec, policy_factory=policy_factory)

    def _policy_for(self, session_key) -> MotChunkARPolicy:
        def factory():
            policy = self._policy_factory()
            if self._video_plan_callback is not None:
                policy.video_plan_callback = self._video_plan_callback
            if self._execution_options is not None:
                policy.configure_execution(**self._execution_options)
            return policy
        return self._sessions.get_or_create(session_key, factory)

    def infer_batch(self, prepared) -> VgaMotEngineOutput:
        if self._lockstep_batch:
            return self._infer_lockstep(prepared)
        actions = []
        anchors = []
        for sample in prepared.samples:
            policy = self._policy_for(sample.session_key)
            device = policy.device
            # proprio_condition is already whatever step() needs (z-scored
            # when this session's policy has proprio_encoder wired, raw
            # physical otherwise, per preprocessing.py's own docstring) --
            # this engine only runs the forward pass, never normalizes.
            recent_frames = [
                frame.unsqueeze(0).to(device=device)
                for frame in getattr(sample, "recent_frames", ())
            ]
            out = policy.step(
                sample.obs_pixels.unsqueeze(0).to(device=device),
                sample.proprio_condition.unsqueeze(0).to(device=device),
                sample.instruction,
                # only a mot_history_clip session ever receives frames
                **({"recent_frames": recent_frames} if recent_frames else {}),
            )
            actions.append(out["action"])
            anchors.append(out["anchor"])
        return VgaMotEngineOutput(
            normalized_actions=torch.cat(actions, dim=0),
            anchor=torch.cat(anchors, dim=0),
        )

    def reset(self):
        """Replica-wide reset: drop every session, not just one."""

        self._sessions = SessionStateStore()
        self._cohort = None

    def reset_session(self, session):
        """Release exactly this session's ``MotChunkARPolicy`` (its
        ``_window``/``_history_frames``/lockstep counters). Never touches the
        shared ``dit``/``action_tower``/``vae``/schedulers ``policy_factory``
        closes over, and never touches another session's entry."""

        self._sessions.release(session)
        if self._cohort is not None and session in self._cohort['keys']:
            self._cohort['released'].add(session)
            if self._cohort['released'] == set(self._cohort['keys']):
                self._cohort = None

    @property
    def metadata(self):
        return {
            "engine": self.implementation,
            "capabilities": {"async_action_denoising": False},
        }


__all__ = ["WallxEngine"]
